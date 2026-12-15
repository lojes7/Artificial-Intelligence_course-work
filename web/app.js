// Presentation state uses only the exported results. Live uploads are kept in memory.
const $ = (id) => document.getElementById(id);
const main = $("content");
const colors = ["#2159dd", "#099b94", "#e78e30", "#9b5ac5", "#538297"];
const groups = ["A0", "B0", "C0", "D0", "E0"];
const names = { A0: "关闭增强", B0: "仅 BCE", C0: "基准 U-Net", D0: "注意力门", E0: "轻量 U-Net" };
const num = (v, n = 3) => (v == null ? "—" : Number(v).toFixed(n));
const pct = (v) => (v == null ? "—" : num(v * 100, 1) + "%");
const gap = (v) => (v > 0 ? "+" : "") + num(v);
const icon = (d) => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${d}"/></svg>`;
const arrow = icon("M5 12h14m-6-6 6 6-6 6");
const title = (text, p, tag = "") =>
  `<div class="title"><div><h1>${text}</h1><p>${p}</p></div>${tag ? '<span class="tag">' + tag + "</span>" : ""}</div>`;
const pager = (link, label) => `<div class="pager"><a href="#${link}">${label} ${arrow}</a></div>`;
const path = (i, s) => `/cases/${i}-${s}.png`;
const heading = (name, extra = "") => `<div class="subhead"><h2>${name}</h2>${extra}</div>`;
const table = (headers, rows, chosen = []) =>
  `<div class="tableWrap"><table><thead><tr>${headers.map((h) => "<th>" + h + "</th>").join("")}</tr></thead><tbody>${rows.map((r, i) => `<tr class="${chosen.includes(i) ? "chosen" : ""}">${r.map((t) => "<td>" + t + "</td>").join("")}</tr>`).join("")}</tbody></table></div>`;
const legend = (labels) =>
  `<span class="legend">${labels.map((l, i) => `<i class="dot" style="background:${colors[i]}"></i>${l}`).join("")}</span>`;
let data,
  dev,
  results,
  current = 0,
  viewId = 0;
let releaseUpload = () => {};

// Inline SVG keeps the charts offline, with numeric axes and real data ranges.
function graph(label, series, xMax = 1, yMax = 1, epochs = false) {
  const X = (x) => 44 + (438 * (x - (epochs ? 1 : 0))) / (xMax - (epochs ? 1 : 0)),
    Y = (y) => 204 - (184 * y) / yMax;
  let s = "";
  for (let j = 0; j <= 4; j++) {
    const y = Y((yMax * j) / 4),
      v = epochs ? Math.round(1 + ((xMax - 1) * j) / 4) : j / 4;
    s += `<path stroke="#e0e7f1" stroke-width="1" d="M44 ${y} H482"/><text x="36" y="${y + 4}" text-anchor="end">${num((yMax * j) / 4, 2)}</text><text x="${X(v)}" y="225" text-anchor="middle">${v}</text>`;
  }
  series.forEach((line, i) => {
    s += `<polyline stroke="${colors[i]}" stroke-width="2.6" fill="none" points="${line.map(([x, y]) => X(x) + "," + Y(y)).join(" ")}"/>`;
    if (epochs)
      s += line
        .map(
          ([x, y]) =>
            `<circle cx="${X(x)}" cy="${Y(y)}" r="3" fill="${colors[i]}"><title>第 ${x} 轮 · ${num(y, 4)}</title></circle>`,
        )
        .join("");
  });
  return `<svg class="chart" viewBox="0 0 500 234" role="img" aria-label="${label}">${s}</svg>`;
}
function chart(label, keys, plot, caption) {
  return `<div class="panel"><div class="row"><h3>${label}</h3>${legend(keys)}</div>${plot}<p class="caption">${caption}</p></div>`;
}
function boxplot(metric) {
  let s = "";
  const x = (v) => 55 + 410 * v;
  for (let j = 0; j < 5; j++)
    s += `<path d="M${x(j / 4)} 12v180" stroke="#dfe6f2" stroke-width="1"/><text x="${x(j / 4)}" y="214" text-anchor="middle">${j / 4}</text>`;
  groups.forEach((k, i) => {
    const vals = results[k].patients
      .filter((p) => p.tp + p.fn)
      .map((p) => p[metric])
      .sort((a, b) => a - b);
    const q = (t) => {
      const r = t * (vals.length - 1),
        a = Math.floor(r);
      return vals[a] + (r - a) * (vals[Math.ceil(r)] - vals[a]);
    };
    const y = 26 + i * 37;
    s += `<text x="9" y="${y + 4}">${k[0]}</text><path d="M${x(q(0))} ${y}H${x(q(1))}" stroke="#738aa6"/><rect x="${x(q(0.25))}" y="${y - 9}" height="18" width="${x(q(0.75)) - x(q(0.25))}" fill="#c6d8ff"/><path d="M${x(q(0.5))} ${y - 11}v22" stroke="#113b87"/>`;
    s += vals
      .map(
        (v) =>
          `<circle cx="${x(v)}" cy="${y}" r="2.7" fill="#214ea28c"><title>${num(v)}</title></circle>`,
      )
      .join("");
  });
  return `<div class="panel"><h3>患者 ${metric === "dice" ? "Dice" : "IoU"} 分布</h3><svg class="chart" viewBox="0 0 500 228" role="img" aria-label="患者分数箱线图">${s}</svg><p class="caption">横线表示极差，色块表示中间 50%，深色竖线为中位数。每点代表一位患者。</p></div>`;
}
function image(src) {
  const im = new Image();
  im.src = src;
  return im.decode().then(() => im);
}
const frame = (id, text) =>
  `<figure><canvas id="${id}" width="256" height="256" aria-label="${text}"></canvas><figcaption>${text}</figcaption></figure>`;
// Recompose a binary mask on a canvas without any threshold or model changes.
async function draw(canvas, base, mask = null, alpha = 0.53, truth = null) {
  const token = (canvas.seq = (canvas.seq || 0) + 1);
  const [im, m, t] = await Promise.all([image(base), mask && image(mask), truth && image(truth)]);
  if (canvas.seq !== token) return;
  const w = (canvas.width = im.width),
    h = (canvas.height = im.height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const read = (obj) => {
    ctx.drawImage(obj, 0, 0);
    return ctx.getImageData(0, 0, w, h);
  };
  const a = read(im),
    b = m && read(m).data,
    c = t && read(t).data;
  const edge = (buf, i) => !buf[i - 4] || !buf[i + 4] || !buf[i - w * 4] || !buf[i + w * 4];
  if (b || c)
    for (let i = 0; i < a.data.length; i += 4) {
      if (b?.[i]) {
        const strength = edge(b, i) && alpha > 0 ? Math.min(1, alpha + 0.36) : alpha;
        for (let j = 0; j < 3; j++)
          a.data[i + j] = a.data[i + j] * (1 - strength) + [25, 222, 222][j] * strength;
      }
      if (c?.[i] && edge(c, i)) a.data.set([255, 183, 57], i);
    }
  ctx.putImageData(a, 0, 0);
}
const film = () =>
  `<div class="film"><button class="step" aria-label="上一个病例" data-delta="-1">${icon("M15 5l-7 7 7 7")}</button>${data.cases.map((r, i) => `<button data-case="${i}" title="${r.label}" aria-label="${r.label}"><img src="${path(r.id, "x")}" alt=""></button>`).join("")}<button class="step" aria-label="下一个病例" data-delta="1">${icon("M9 5l7 7-7 7")}</button></div>`;
function linkFilm(refresh) {
  function change(i) {
    current = (i + data.cases.length) % data.cases.length;
    document
      .querySelectorAll("[data-case]")
      .forEach((b) => b.setAttribute("aria-pressed", Number(b.dataset.case) === current));
    refresh(data.cases[current]);
  }
  document
    .querySelectorAll("[data-case]")
    .forEach((b) => (b.onclick = () => change(Number(b.dataset.case))));
  document
    .querySelectorAll("[data-delta]")
    .forEach((b) => (b.onclick = () => change(current + Number(b.dataset.delta))));
  change(current);
}
function opacityControl() {
  return '<div><label class="row" for="opacity">叠加强度 <span id="percent">52%</span></label><input id="opacity" type="range" min="0" max="100" value="52"></div>';
}
function training() {
  const c = data.config,
    r = results.published,
    s = data.splits;
  const total = Object.values(s).reduce((a, v) => a + v.patients, 0);
  const slices = Object.values(s).reduce((a, v) => a + v.slices, 0);
  const cohort = data.devOnly ? "验证集" : "独立测试集";
  main.innerHTML =
    title(
      "脑部 MRI 异常区域分割",
      "从一张 FLAIR 切片中定位异常区域，逐层对照模型预测与人工标注。",
      cohort + " · " + r.n + " 位患者",
    ) +
    `<section class="viewer">
      <div class="lightbox"><div class="scans">${frame("original", "FLAIR 原图")}${frame("overlay", "分割叠加")}</div>${film()}</div>
      <aside>
       <div><div class="row"><h2 id="caseName"></h2><small id="count"></small></div><p class="info" id="identifier"></p></div>
       <div class="stack line">
         <label class="toggle"><i class="dot"></i>模型预测<input id="prediction" type="checkbox" checked></label>
         <label class="toggle"><i class="dot ref"></i>人工标注<input id="truth" type="checkbox" checked></label>
         ${opacityControl()}
       </div>
       <div class="line"><div class="metric" id="metrics"></div><p id="story" class="info"></p></div>
       <div class="row"><small>${dev.selected[0]} 组 · ${names[dev.selected]}</small><button id="live">用此图推理 ${arrow}</button></div>
      </aside>
    </section>` +
    heading(
      "训练数据与独立测试",
      '<span class="caption">TCGA-LGG　' +
        total +
        " 位患者，共 " +
        slices.toLocaleString() +
        " 张切片</span>",
    ) +
    `<section class="grid"><div class="panel"><h3>按患者分组</h3><div class="strip block">${Object.values(
      s,
    )
      .map(
        (item, i) =>
          `<span style="width:${(item.patients / total) * 100}%;background:${["#2359ce", "#087e84", "#6c7796"][i]}">${item.patients} 人</span>`,
      )
      .join("")}</div>
    ${table(
      ["集合", "切片", "空标注", "前景占比"],
      Object.values(s).map((v, i) => [["训练", "验证", "测试"][i], v.slices, v.empty, pct(v.fraction)]),
    )}
    <p class="info">同一患者的全部切片属于同一集合。仅在训练时随机翻转、旋转并调整强度，保留空标注切片来检查误报。</p></div>
    <div class="panel"><h3>二维 U-Net 基准模型</h3><div class="arch"><b>FLAIR</b>${arrow}<b>编码</b>${arrow}<b>解码</b>${arrow}<b>掩膜</b></div>
    <p class="info">从数据集三通道 TIFF 取第 2 通道，按非零像素的第 1 和第 99 百分位归一化。等比补边到 ${c.size} × ${c.size}，经四次下采样提取特征，解码时通过跳跃连接恢复边界。</p>
    <p class="info block">基准组对 BCE 与 Dice 损失各赋一半权重。AdamW 训练 ${c.epochs} 轮，每批 ${c.batch} 张。将输出概率恢复至原尺寸后，以 ${c.threshold} 为阈值生成二值掩膜。</p></div></section>` +
    heading(
      "学习曲线",
      `<select id="curveRun" aria-label="训练组与折次">${Object.keys(data.runs)
        .map(
          (k) =>
            `<option value="${k}" ${k === "C0" ? "selected" : ""}>${k[0]} 组 · ${names[k]} · F${k[1]}</option>`,
        )
        .join("")}</select>`,
    ) +
    '<section class="grid" id="learning"></section>' +
    pager("comparison", "查看五组对比实验");
  $("curveRun").onchange = () => {
    const key = $("curveRun").value,
      ep = data.runs[key];
    const lines = (keys) => keys.map((k) => ep.map((t) => [t.epoch, t[k]]));
    $("learning").innerHTML =
      chart(
        key === "B0" ? "二元交叉熵" : "组合损失",
        ["训练", "验证"],
        graph(
          "损失",
          lines(["train", "val"]),
          ep.length,
          Math.max(1, ...ep.flatMap((t) => [t.train, t.val])),
          true,
        ),
        "横轴为训练轮次，纵轴为损失。",
      ) +
      chart(
        "验证集重叠度",
        ["Dice", "IoU"],
        graph("重叠度", lines(["dice", "iou"]), ep.length, 1, true),
        "每位患者的所有切片先合并计数，再对患者取平均。",
      );
  };
  $("curveRun").onchange();
  const render = () => {
    const i = data.cases[current].id;
    $("percent").textContent = $("opacity").value + "%";
    draw(
      $("overlay"),
      path(i, "x"),
      $("prediction").checked && path(i, "result"),
      $("opacity").value / 100,
      $("truth").checked && path(i, "y"),
    );
  };
  linkFilm((s) => {
    $("caseName").textContent = s.label;
    $("count").textContent = current + 1 + " / " + data.cases.length;
    const patient = r.patients.find((p) => p.patient === s.patient);
    $("identifier").textContent = s.patient + "　切片 " + s.slice + "\n患者 Dice " + num(patient.dice);
    $("metrics").innerHTML =
      `<div><small>切片 Dice</small><b>${num(s.dice)}</b></div><div><small>切片 IoU</small><b>${num(s.iou)}</b></div>`;
    $("story").textContent =
      s.tp + s.fn
        ? `标注 ${s.tp + s.fn} 像素，其中漏分 ${s.fn}，另有 ${s.fp} 个误报像素。`
        : `本张标注为空，误报 ${s.fp} 像素。`;
    draw($("original"), path(s.id, "x"));
    render();
  });
  for (const id of ["truth", "prediction", "opacity"]) $(id).oninput = render;
  $("live").onclick = () => {
    location.hash = "inference/" + data.cases[current].id;
  };
}
// Comparisons always use raw masks. The selected display model may also apply cleanup.
function comparison() {
  const opts = (active) =>
    groups
      .map(
        (k) =>
          `<option ${k === active ? "selected" : ""} value="${k}">${k[0]} 组 · ${names[k]}</option>`,
      )
      .join("");
  const r = results;
  const rows = groups.map((k) => [
    k[0] + "　" + names[k],
    num(dev.scores[k].dice),
    num(r[k].dice),
    num(r[k].iou),
    num(r[k].precision),
    num(r[k].recall),
    pct(r[k].fpr_empty),
    num(r[k].auc),
    num(r[k].ap),
  ]);
  main.innerHTML =
    title(
      "五组对比实验",
      "以 C 组为基准，每次改变一个因素。对比采用相同测试患者、统一阈值和未经后处理的预测。",
    ) +
    `<div class="panel">
      <div class="row"><h2>验证与测试表现</h2><span class="tag">按验证集 Dice 选中 ${dev.selected[0]} 组</span></div>
      ${table(["实验组", "验证 Dice", "测试 Dice", "IoU", "精确率", "召回率", "空片误报率", "ROC-AUC", "AP"], rows, [groups.indexOf(dev.selected)])}
      <p class="caption">除验证 Dice 外均为独立测试结果。空片误报率为出现预测前景的空标注切片占比。精确率分母为零时排除该患者。</p>
      ${dev.scores.B0.positive_pixels === 0 ? `<p class="info block">仅用 BCE 的 B 组在 F0 验证集上最高前景概率为 ${num(dev.scores.B0.max_probability, 4)}，低于统一阈值 ${data.config.threshold}。因此所有验证切片都预测为背景。训练集前景仅占 ${pct(data.splits.train.fraction)}，逐像素损失下降也可能伴随完全漏分。ROC 和 PR 使用连续概率，可帮助区分排序能力与阈值下的分割效果。</p>` : ""}
      <div class="note block">相对基准组，关闭增强后 Dice 变化 ${gap(r.A0.dice - r.C0.dice)}，仅用 BCE 时变化 ${gap(r.B0.dice - r.C0.dice)}，增加注意力门后变化 ${gap(r.D0.dice - r.C0.dice)}，通道减半后变化 ${gap(r.E0.dice - r.C0.dice)}。结果仅对应本次划分。</div>
    </div>` +
    heading(
      "同一切片，两组预测",
      '<span class="legend"><i class="dot"></i>预测<i class="dot ref"></i>标注</span>',
    ) +
    `<div class="grid"><select aria-label="左侧模型" id="left">${opts("C0")}</select><select aria-label="右侧模型" id="right">${opts("D0")}</select></div>
    <div class="lightbox black block"><div class="scans">${frame("leftImg", "")}${frame("rightImg", "")}</div>${film()}</div>
    <p class="info block" id="paired"></p>
    <section class="grid block">${boxplot("dice")}${boxplot("iou")}</section>
    <section class="grid block" id="curves"></section>` +
    heading("漏分与误报") +
    `<div class="panel"><div class="row"><h3 id="errorTitle"></h3>
    <select id="err" aria-label="错误案例">${data.cases.map((s, i) => `<option value="${i}" ${s.label.includes("漏分最多") ? "selected" : ""}>${s.label}</option>`).join("")}</select></div>
    <div class="wide"><img class="bigImage" id="errors" alt="原图、标注、预测、错误分布、熵图"></div>
    <p class="caption">从左到右为原图、人工标注、发布模型预测、误差分布和预测熵。误差图黄色为漏分，红色为误报。</p><p id="why" class="info block"></p></div>` +
    pager("reliability", "查看可靠性分析");
  function update(s) {
    const keys = [$("left").value, $("right").value];
    ["left", "right"].forEach((id, j) => {
      const el = $(id + "Img");
      const one = s.raw[keys[j]];
      el.nextElementSibling.textContent =
        keys[j][0] + " 组 · " + (s.tp + s.fn ? "Dice " + num(one.dice) : "误报 " + one.fp + " px");
      draw(el, path(s.id, "x"), path(s.id, keys[j]), 0.52, path(s.id, "y"));
    });
    $("paired").textContent =
      s.label +
      "　" +
      s.patient +
      "　切片 " +
      s.slice +
      "　｜　两组测试集平均 Dice 之差（右减左） " +
      gap(r[keys[1]].dice - r[keys[0]].dice);
    $("curves").innerHTML = ["roc", "pr"]
      .map((k) =>
        chart(
          k === "roc" ? "ROC 曲线" : "PR 曲线",
          keys.map((v) => v[0] + " 组"),
          graph(
            k,
            keys.map((v) => r[v][k]),
          ),
          k === "roc"
            ? "横轴为假阳性率，纵轴为真阳性率。"
            : "横轴为召回率，纵轴为精确率。前景比例 " + pct(r[keys[0]].prevalence) + "。",
        ),
      )
      .join("");
  }
  linkFilm(update);
  $("left").onchange = $("right").onchange = () => update(data.cases[current]);
  $("err").onchange = () => {
    const s = data.cases[$("err").value];
    $("errors").src = path(s.id, "panel");
    $("errorTitle").textContent = s.patient + "　切片 " + s.slice;
    const patient = results.published.patients.find((p) => p.patient === s.patient);
    const original = s.raw[dev.selected];
    let hint;
    if (!s.tp && !patient.tp && patient.fn) {
      hint = `该患者全部切片共有 ${patient.fn} 个标注前景像素，模型全部漏分。单张切片分数低与整例定位失败需要区分。`;
    } else if (original.tp !== s.tp || original.fp !== s.fp) {
      hint = `连通域筛选去掉了 ${original.fp - s.fp} 个误报像素，也删掉了 ${original.tp - s.tp} 个正确前景像素。面积小的预测区域可能包含真实前景。`;
    } else if (!s.fn && !s.fp) hint = "本张与标注一致。";
    else if (!s.tp && s.fn)
      hint =
        s.fn > 1000
          ? "这张切片标注范围较大，筛选前就没有命中。可对照原图与熵图检查边界不清、模型高置信度漏分的区域。"
          : "筛选前也没有命中该区域。输入缩小时，细小结构可能丢失，需要对照更高分辨率的训练结果验证。";
    else if (!s.tp && !s.fn) hint = "这张切片标注为空。可检查预测区域与背景高亮信号是否重合。";
    else
      hint = `本张标注 ${s.tp + s.fn} 像素，模型预测 ${s.tp + s.fp} 像素。${s.fp > s.fn ? "预测轮廓外扩，可结合局部亮度检查误报区域。" : "模型覆盖了 " + pct(s.recall) + " 的标注区域，漏分位置可在误差图中核对。"}`;
    $("why").textContent = `漏分 ${s.fn} 像素，误报 ${s.fp} 像素。${hint}`;
  };
  $("err").onchange();
}
function reliability() {
  const v = dev,
    raw = results[v.selected],
    pub = results.published,
    cases = data.cases;
  const cv = Array.from({ length: 5 }, (_, i) => v.scores["C" + i]);
  const ms = (a) => a.map((x) => num(x, 2)).join(" / ");
  main.innerHTML =
    title(
      "可靠性分析",
      "交叉验证、后处理选参和扰动实验在开发集内完成。独立测试用于检验已冻结的推理方案。",
    ) +
    `<section class="grid"><div class="panel"><h2>患者级五折验证</h2>
    ${table(
      ["基准组 C", "患者数", "Dice", "IoU"],
      cv.map((s, i) => ["F" + i, s.n, num(s.dice), num(s.iou)]),
    )}
    <p>五折 Dice 均值与样本标准差为 ${num(v.cv.mean)} ± ${num(v.cv.std)}。汇总 ${v.cv.n} 位患者的折外预测后，平均 Dice 为 ${num(v.cv.pooled)}。</p></div>
    <div class="panel"><h2>小区域筛选</h2>
    ${table(
      ["面积下限", "验证 Dice", "空片误报率", "小区域全漏"],
      v.areas.map((s) => [s.area || "关闭", num(s.dice, 4), pct(s.fpr_empty), s.miss + " / " + s.small]),
      [v.areas.findIndex((s) => s.area === v.area)],
    )}
    <p>发布模型按验证结果${v.area ? "删除面积小于 " + v.area + " 像素的八连通区域" : "关闭筛选"}。测试 Dice 从 ${num(raw.dice, 4)} 变为 ${num(pub.dice, 4)}，IoU 从 ${num(raw.iou, 4)} 变为 ${num(pub.iou, 4)}。小区域指面积不超过 64 像素的标注连通域。</p></div></section>
    ${heading("预测的不确定性", '<select id="unc" aria-label="不确定性案例">' + cases.map((s, i) => '<option value="' + i + '">' + s.label + "</option>").join("") + "</select>")}
    <section class="viewer"><div class="scans">${frame("before", "去噪前 · 青色")}${frame("after", "筛选后 · 青色")}</div>
    <aside><h3>预测熵</h3><img id="heat" alt="不确定性热图" class="black" width="100%"><p class="info">越亮表示概率越接近 0.5。暗区也可能出现高置信度错误。</p></aside></section>
    <p class="info block" id="change"></p>
    <p class="info">上图为独立测试案例，橙色轮廓代表标注。F0 验证集中，正确像素平均熵为 ${num(v.entropy.correct, 4)} bit，错误像素为 ${num(v.entropy.wrong, 4)} bit。预测熵不等同于诊断置信度。</p>
    ${heading("输入扰动与计算开销")}
    <section class="grid"><div class="panel"><h3>F0 验证集压力测试</h3>
    ${table(
      ["扰动", "干净 Dice", "扰动 Dice", "下降量", "扰动 IoU"],
      v.stress.map((s) => [
        s.kind === "noise" ? "噪声 σ " + s.level : "平移 " + s.level + " px",
        num(s.base),
        num(s.dice),
        gap(s.drop),
        num(s.iou),
      ]),
    )}
    <p class="caption">固定种子加入高斯噪声，或同步水平平移图像和标注。仅在两次输入的有效重叠区域比较。</p></div>
    <div class="panel"><h3>单张切片耗时</h3>
    ${table(
      ["组别", "参数量", "权重 MiB", "验证 Dice"],
      Object.entries(v.latency).map(([k, d]) => [
        k[0],
        d.params.toLocaleString(),
        num(d.bytes / 1048576, 2),
        num(v.scores[k].dice),
      ]),
    )}
    ${table(
      ["组别", "前向 ms", "端到端 ms", "加载 ms"],
      Object.entries(v.latency).map(([k, d]) => [k[0], ms(d.forward), ms(d.total), num(d.startup, 2)]),
    )}
    <p class="caption">${v.device}。预热 10 次后运行 100 次，前向与端到端均显示中位数 / P95。原始模型端到端耗时含解码和图像导出，不含 HTTP 传输。</p></div></section>
    <p class="note block">二维单通道输入未利用相邻切片和其他序列。下采样可能抹去小区域，当前数据也无法验证跨设备、跨医院的泛化能力。下一步可比较多模态输入，并在独立来源的数据上复核。</p>` +
    pager("inference", "进入现场推理");
  $("unc").selectedIndex = Math.max(
    0,
    cases.findIndex((s) => s.label === "去除误报"),
  );
  $("unc").onchange = () => {
    const item = cases[$("unc").value],
      i = item.id,
      before = item.raw[v.selected];
    $("change").textContent =
      `${item.patient}　切片 ${item.slice}　筛选去除 ${before.fp - item.fp} 个误报像素，误删 ${before.tp - item.tp} 个正确前景像素。切片 Dice 由 ${num(before.dice, 4)} 变为 ${num(item.dice, 4)}。`;
    draw($("before"), path(i, "x"), path(i, v.selected), 0.52, path(i, "y"));
    draw($("after"), path(i, "x"), path(i, "result"), 0.52, path(i, "y"));
    $("heat").src = path(i, "entropy");
  };
  $("unc").onchange();
}
// The full comparison is optional so an original-only release remains usable.
async function loadComparison(token) {
  const resp = await fetch("/api/round2").catch(() => null);
  if (!resp?.ok) return;
  const metrics = await resp.json();
  if (token !== viewId) return;
  const tests = metrics.scores.filter((s) => s.split === "test" && s.model !== "R2_gray");
  const gray = metrics.scores.find((s) => s.split === "test" && s.model === "R2_gray");
  if (gray) {
    const base = tests.find((s) => s.model === "D0");
    $("models").querySelector("small").textContent =
      `R2 建议用原始三通道 TIFF。只有灰度 FLAIR 时，R2 会复制通道，测试 Dice 为 ${num(gray.dice)}，D0 为 ${num(base.dice)}。`;
  }
  const rows = tests.map((s) => {
    const band = (name) => metrics.by_area.find((b) => b.split === "test" && b.model === s.model && b.band === name);
    const count = (b) => b.miss + " / " + b.n;
    return [s.model, num(s.dice), num(s.iou), pct(s.recall), count(band("tiny")),
      count(band("positive")), s.false_positives + " / " + s.empty];
  });
  $("round2Scores").innerHTML = heading("两轮模型在同一测试集上的表现", '<small>独立患者 · 原始 TIFF</small>') +
    table(["模型", "Dice ↑", "IoU ↑", "召回率 ↑", "极小区域漏分 ↓", "全部阳性漏分 ↓", "空标注误报 ↓"], rows) +
    '<p class="note block">前三项按患者取平均。极小区域指人工标注面积为 1 至 256 像素的切片。预测与人工标注完全无重合计为漏分。单张上传结果不参与此表统计。</p>' +
    '<div class="actions"><a class="button" href="/api/round2/examples.png" target="_blank" rel="noopener">查看典型切片 ↗</a><a href="/api/round2/tiny.png" target="_blank" rel="noopener">查看全部极小区域切片 ↗</a></div>';
  $("round2Scores").hidden = false;
}
// An upload is never persisted. Use a generation counter to discard stale requests.
async function live(sample, token) {
  main.innerHTML =
    title(
      "现场推理",
      "上传一张已脱敏的 FLAIR 切片，使用本机权重生成与原图对齐的分割结果。",
      "本机处理 · 不保存上传内容",
    ) +
    `<section class="grid"><div class="panel stack upload">
    <div class="row"><h2>选择切片</h2><select id="kind" aria-label="输入类型"><option value="auto">自动识别格式</option><option value="flair">单通道 FLAIR</option><option value="kaggle">数据集三通道 TIFF</option></select></div>
    <div id="models" hidden>
      <label class="row" for="model">推理模型<select id="model">
        <option value="original">D0 · 原模型</option>
        <option value="R2">R2 · 第二轮</option>
        <option value="both">D0 与 R2 同图对照</option>
      </select></label>
      <small>请优先使用原始三通道 TIFF。灰度图仅有 FLAIR，R2 会将其复制到三个通道。</small>
    </div>
    <div class="drop" id="drop">
      <div id="prompt">${icon("M4 15v5h16v-5M12 16V3m-6 6 6-6 6 6")}<h3>将切片拖到这里</h3></div>
      <img id="preview" alt="输入切片预览" hidden>
      <button id="choose">从本机选择图片</button>
      <input type="file" id="file" accept=".png,.tif,.tiff" hidden>
      <small id="filename">灰度 PNG、TIFF 或数据集 TIFF，最大 8 MB</small>
    </div>
    <div class="actions"><button id="sample">加载公开样例</button><a id="sampleSave" download="flair-sample.png">下载样例 ↓</a></div>
    <button class="button" disabled id="run">运行分割 ${arrow}</button>
    <p class="info">请使用 32 至 2048 像素的单帧图像。格式检查无法确认医学模态，普通照片不适用。本实验不用于诊断。</p>
    </div>
    <div class="panel stack upload"><div class="row"><h2>推理结果</h2><small id="version"></small></div>
    <p id="message" role="status">正在检查模型…</p>
    <div id="output" class="stack" hidden>
       <div class="scans black">${frame("outputMask", "二值掩膜")}${frame("outputMix", "叠加图")}</div>
       ${opacityControl()}
       <div class="actions"><a class="button" id="maskFile" download="mask.png">下载掩膜</a><a id="mixFile" download="overlay.png">下载叠加图 ↓</a></div>
       <small>青色表示预测前景。上传切片没有对应的人工标注，因此不计算重叠指标。</small>
    </div></div></section>
    <section id="round2Scores" hidden></section>`;
  let ready = false,
    input = null,
    request = 0,
    result = null,
    baseline = null;
  const valid = (n) => token === viewId && n === request;
  const tell = (s, error = false) => {
    $("message").textContent = s;
    $("message").classList.toggle("error", error);
  };
  const clear = () => {
    request++;
    $("output").hidden = true;
    for (const key of ["maskFile", "mixFile"]) $(key).removeAttribute("href");
    result = baseline = null;
  };
  releaseUpload = () => {
    request++;
    input = null;
    result = baseline = null;
  };
  async function post(route, file, model = "original") {
    const query = new URLSearchParams({kind: $("kind").value, model});
    const resp = await fetch("/api/" + route + "?" + query, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    });
    if (!resp.ok) throw Error((await resp.json()).detail || "请求失败");
    return resp.json();
  }
  async function select(file) {
    clear();
    const n = request;
    $("run").disabled = true;
    input = file;
    $("preview").hidden = true;
    $("prompt").hidden = false;
    $("filename").textContent = file.name;
    try {
      if (file.size > 8 * 1024 * 1024) throw Error("图片不能超过 8 MB");
      const obj = await post("preview", file);
      if (!valid(n)) return;
      $("preview").src = obj.original;
      $("preview").hidden = false;
      $("prompt").hidden = true;
      $("choose").textContent = "更换图片";
      $("run").disabled = !ready;
      tell(ready ? "预览已生成，点击运行分割。" : "权重不可用，无法推理。", !ready);
    } catch (e) {
      if (valid(n)) {
        tell(e.message, true);
        input = null;
      }
    }
  }
  async function repaint() {
    if (!result) return;
    const n = request,
      alpha = Number($("opacity").value);
    $("percent").textContent = alpha + "%";
    // In comparison mode both views share the same opacity and FLAIR background.
    await Promise.all([
      draw($("outputMix"), result.original, result.mask, alpha / 100),
      baseline && draw($("outputMask"), baseline.original, baseline.mask, alpha / 100),
    ]);
    if (valid(n) && Number($("opacity").value) === alpha) $("mixFile").href = $("outputMix").toDataURL();
  }
  $("opacity").oninput = repaint;
  $("run").onclick = async () => {
    if (!input || !ready) return;
    clear();
    const n = request;
    $("run").disabled = true;
    tell("正在运行模型…");
    try {
      // Serialize predictions because the backend limits concurrency to one.
      const mode = $("model").value;
      const first = mode === "both" ? await post("predict", input) : null;
      if (!valid(n)) return;
      const r = await post("predict", input, first ? "R2" : mode);
      if (!valid(n)) return;
      if ((mode === "R2" || first) && r.model !== "R2") throw Error("第二轮权重未加载");
      result = r;
      baseline = first;
      $("outputMask").nextElementSibling.textContent = first ? "D0 · 原模型" : "二值掩膜";
      $("outputMix").nextElementSibling.textContent = first ? "R2 · 第二轮" : "叠加图";
      await Promise.all([!first && draw($("outputMask"), r.mask), repaint()]);
      if (!valid(n)) return;
      $("output").hidden = false;
      $("maskFile").href = r.mask;
      $("maskFile").textContent = first ? "下载 R2 掩膜" : "下载掩膜";
      $("mixFile").textContent = first ? "下载 R2 叠加图 ↓" : "下载叠加图 ↓";
      $("maskFile").download = r.model + "-mask.png";
      $("mixFile").download = r.model + "-overlay.png";
      const line = (a) => `${a.model}　${a.pixels ? "前景 " + a.pixels.toLocaleString() + " 像素 · " + pct(a.pixels/(a.width*a.height)) : "未预测到前景"}　${a.elapsed_ms} ms`;
      const source = r.model === "R2" ? (r.input_channels === 3 ? "三通道 TIFF" : "灰度输入 · 通道复制") : "FLAIR";
      tell([`${r.width} × ${r.height}　${source}`, first && line(first), line(r)].filter(Boolean).join("\n"));
    } catch (e) {
      if (valid(n)) tell(e.message, true);
    } finally {
      if (valid(n)) $("run").disabled = false;
    }
  };
  $("choose").onclick = () => $("file").click();
  $("file").onchange = (e) => {
    const f = e.target.files[0];
    if (f) select(f);
    e.target.value = "";
  };
  $("model").onchange = () => {
    clear();
    if (input) select(input);
    else tell("选择切片后运行分割。");
  };
  $("kind").onchange = () => {
    if (input) select(input);
  };
  $("drop").ondragover = (e) => {
    e.preventDefault();
    $("drop").classList.add("drag");
  };
  $("drop").ondragleave = () => $("drop").classList.remove("drag");
  $("drop").ondrop = (e) => {
    e.preventDefault();
    $("drop").classList.remove("drag");
    const f = e.dataTransfer.files[0];
    if (f) select(f);
  };
  const id = data?.cases.find((c) => String(c.id) === sample)?.id ?? data?.cases[0].id;
  $("sample").hidden = $("sampleSave").hidden = id == null;
  $("sampleSave").href = path(id, "input");
  $("sample").onclick = async () => {
    clear();
    const n = request;
    $("run").disabled = true;
    try {
      const response = await fetch(path(id, "input"));
      if (!response.ok) throw Error("样例暂不可用");
      const file = new File([await response.blob()], "FLAIR-" + id + ".png");
      if (valid(n)) {
        $("kind").value = "auto";
        await select(file);
      }
    } catch (e) {
      if (valid(n)) tell(e.message, true);
    }
  };
  try {
    const status = await (await fetch("/api/status")).json();
    if (token !== viewId) return;
    ready = status.ready && (!data || status.version === data.version);
    $("version").textContent = ready ? "权重 " + status.version : "模型未就绪";
    if (ready && status.round2) {
      $("models").hidden = false;
      $("version").textContent = "D0 · " + status.version + "　R2 · " + status.round2;
      if (sample === "both") $("model").value = "both";
      loadComparison(token);
    }
    if (!ready) tell("模型权重缺失或版本不一致，请检查发布文件。", true);
    else if (sample && sample !== "both" && id != null) await $("sample").onclick();
    else if (!input) tell("选择切片并运行分割后，此处将显示二值掩膜和叠加图。");
  } catch {
    if (token === viewId) tell("无法连接本机服务。", true);
  }
}
function navigate() {
  releaseUpload();
  const token = ++viewId;
  const [part, sample] = location.hash.slice(1).split("/");
  document.querySelectorAll("header a").forEach((a) => {
    if (a.hash === "#" + (part || "training")) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  if (part === "inference") live(sample, token);
  else if (!data)
    main.innerHTML = '<p class="note block">暂时无法加载实验结果，请检查服务与结果文件。</p>';
  else if (part === "comparison") comparison();
  else if (part === "reliability") reliability();
  else training();
  window.scrollTo(0, 0);
}
async function boot() {
  const response = await fetch("/api/summary").catch(() => null);
  if (response?.ok) {
    data = await response.json();
    dev = data.development;
    results = data.test;
  }
  window.addEventListener("hashchange", navigate);
  navigate();
}
boot();
