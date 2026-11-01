// Slides for the Speech CK final project (Vietnamese SER on ViSEC).
// Every number comes from report/report.md (and through it from code/results/).
// Rebuild: npm install pptxgenjs@3.12.0, then node report/build/build_slides.js report/slides.pptx.
// applyTheme comes from the Claude pptx skill; without it, drop the applyTheme call (colors fall back to Office defaults).
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/Users/nhantt/.claude/skills/synced/8a6c3e14-d477-43ff-bbd5-da79fa0a054b_7d9f625b-a8ba-4755-a7db-200e6892ddea/pptx/scripts/apply_theme.js");

const OUT = process.argv[2];
const THEME = {
  name: "ViSEC SER",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2333", lt1: "FFFFFF", dk2: "3B4A63", lt2: "EEF1F6",
    accent1: "D1495B", // angry
    accent2: "E39B1B", // happy
    accent3: "8D99AE", // neutral
    accent4: "1D7A8C", // sad
    accent5: "2E4A7D", accent6: "6B7A8F",
    hlink: "1D7A8C", folHlink: "6B7A8F",
  },
};
const HEX = THEME.colors;
const EMO = { angry: HEX.accent1, happy: HEX.accent2, neutral: HEX.accent3, sad: HEX.accent4 };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Nhận dạng cảm xúc tiếng nói tiếng Việt trên ViSEC";
pres.author = "Nhóm Nhân, Vỹ, Quang";
const C = pres.SchemeColor;
const W = 13.333, M = 0.6;

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.2, w: W - 2 * M, h: 1.6,
      fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 4.0, w: W - 2 * M, h: 2.9,
      fontSize: 20, color: C.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.9,
      fontSize: 34, bold: true, color: C.text1, valign: "middle", align: "left" }, text: "" } },
  ],
  slideNumber: { x: W - 1.0, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: HEX.accent6 },
});

let n = 0;
const tb = (o) => ({ isTextBox: true, margin: 0, objectName: `t${++n}`, ...o });
const box = (slide, x, y, w, h, fill) =>
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, rectRadius: 0.08,
    line: { type: "none" }, objectName: `s${++n}` });
const chartText = { catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontFace: "+mn-lt",
  valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  dataLabelFontSize: 12, dataLabelColor: HEX.dk1, titleFontFace: "+mn-lt", legendFontFace: "+mn-lt" };

// 1. Title ------------------------------------------------------------------
pres.addSection({ title: "Mở đầu" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Mở đầu" });
s.addText("Nhận dạng cảm xúc tiếng nói tiếng Việt trên ViSEC", { placeholder: "title" });
s.addText("Đồ án cuối kỳ · Xử lý tiếng nói · MS HCMUS\nNhân (trưởng nhóm) · Vỹ · Quang", { placeholder: "body" });
[["giận", EMO.angry], ["vui", EMO.happy], ["bình thường", EMO.neutral], ["buồn", EMO.sad]].forEach(([t, c], i) => {
  s.addShape(pres.shapes.OVAL, { x: M + i * 1.9, y: 1.2, w: 0.32, h: 0.32, fill: { color: c }, line: { type: "none" },
    objectName: `dot${i}` });
  s.addText(t, tb({ x: M + i * 1.9 + 0.42, y: 1.2, w: 1.4, h: 0.32, fontSize: 14, color: HEX.lt2, valign: "middle" }));
});
s.addNotes("Giới thiệu đề tài: nhận dạng 4 cảm xúc (giận, vui, bình thường, buồn) từ giọng nói tiếng Việt, trên bộ ViSEC. Bốn màu này dùng thống nhất cho 4 cảm xúc trong toàn bộ slide.");

// 2. Data -------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Mở đầu" });
s.addText("ViSEC: nhỏ và lệch về một người nói", { placeholder: "title" });
const stats = [["5.280", "câu"], ["147", "người nói"], ["3,18 giờ", "âm thanh"], ["1,94 s", "độ dài trung vị"]];
stats.forEach(([v, l], i) => {
  const x = M + i * 3.07;
  box(s, x, 1.55, 2.85, 1.6, HEX.lt2);
  s.addText(v, tb({ x: x + 0.25, y: 1.7, w: 2.4, h: 0.85, fontSize: 36, bold: true, color: C.text1 }));
  s.addText(l, tb({ x: x + 0.25, y: 2.55, w: 2.4, h: 0.4, fontSize: 15, color: C.text2 }));
});
box(s, M, 3.55, 6.0, 2.9, HEX.dk1);
s.addText("42%", tb({ x: M + 0.35, y: 3.75, w: 5.3, h: 1.1, fontSize: 60, bold: true, color: HEX.accent1 }));
s.addText("số câu đến từ speaker 0 (2.217 câu, nữ, giọng Nam). 58% số câu giận cũng là của người này.",
  tb({ x: M + 0.35, y: 4.9, w: 5.3, h: 1.3, fontSize: 16, color: HEX.lt1, valign: "top" }));
s.addChart(pres.charts.BAR, [{ name: "Số câu", labels: ["neutral", "angry", "happy", "sad"], values: [1507, 1466, 1228, 1079] }], {
  x: 7.0, y: 3.55, w: 5.7, h: 2.9, barDir: "bar", chartColors: [EMO.neutral, EMO.angry, EMO.happy, EMO.sad],
  showValue: true, dataLabelPosition: "outEnd", showLegend: false, showTitle: true, title: "Số câu theo cảm xúc",
  titleFontSize: 14, titleColor: HEX.dk1, valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
  ...chartText, objectName: "chart_classes" });
s.addText("Thêm nữa: 75/147 người nói chỉ có 1–2 cảm xúc, nên danh tính người nói gần như tiết lộ nhãn.",
  tb({ x: M, y: 6.6, w: 11.5, h: 0.4, fontSize: 14, italic: true, color: C.text2 }));
s.addNotes("ViSEC là bộ cảm xúc tiếng Việt công khai lớn nhất nhưng chỉ 3 giờ. Điểm quan trọng nhất: speaker 0 chiếm 42% dữ liệu và phần lớn câu giận. Điều này ảnh hưởng cả cách chia dữ liệu lẫn cách đọc kết quả.");

// 3. Evaluation --------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Mở đầu" });
s.addText("Đánh giá trên người nói chưa từng gặp", { placeholder: "title" });
const cols = [
  ["Chia theo người nói", "5 fold, StratifiedGroupKFold. Người nói trong tập test không có trong tập train. File fold cố định, mọi model dùng chung.", HEX.accent4],
  ["Chỉ số UA", "Trung bình recall của 4 lớp. Đoán bừa hoặc đoán một lớp đều được 0,25, bất kể tỷ lệ lớp.", HEX.accent5],
  ["So sánh theo cặp", "Cùng fold, đếm số fold thắng. Khoảng tin cậy 95% bằng bootstrap theo người nói, 1.000 lần.", HEX.accent1],
];
cols.forEach(([h, b, c], i) => {
  const x = M + i * 4.1;
  box(s, x, 1.6, 3.85, 3.6, HEX.lt2);
  s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 1.9, w: 0.6, h: 0.6, fill: { color: c }, line: { type: "none" }, objectName: `ic${i}` });
  s.addText(String(i + 1), tb({ x: x + 0.3, y: 1.9, w: 0.6, h: 0.6, fontSize: 20, bold: true, color: HEX.lt1, align: "center", valign: "middle" }));
  s.addText(h, tb({ x: x + 0.3, y: 2.75, w: 3.3, h: 0.5, fontSize: 20, bold: true, color: C.text1 }));
  s.addText(b, tb({ x: x + 0.3, y: 3.3, w: 3.3, h: 1.8, fontSize: 15, color: C.text2, valign: "top" }));
});
s.addText("Các bài đã công bố trên ViSEC chia theo câu (hoặc không nói rõ), nên nhóm chạy thêm cách chia đó để so sánh.",
  tb({ x: M, y: 5.6, w: 12.1, h: 0.5, fontSize: 15, italic: true, color: C.text2 }));
s.addNotes("Nhóm chọn đánh giá khó hơn các bài trước: người nói ở tập test chưa từng xuất hiện khi train. Đây là điều kiện giống thực tế khi app gặp người dùng mới.");

// 4. Papers ------------------------------------------------------------------
pres.addSection({ title: "Phần 1: Bài báo" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 1: Bài báo" });
s.addText("Năm hướng tiếp cận được chọn đọc sâu", { placeholder: "title" });
const papers = [
  ["ExHuBERT", "Interspeech 2024", "Mở rộng HuBERT lên 48 tầng, fine-tune trên 37 bộ cảm xúc"],
  ["EmotionThinker", "2025", "Model âm thanh–ngôn ngữ suy luận cảm xúc, học tăng cường, tăng cường ngữ điệu"],
  ["Emo-DNA", "2024", "Tách và căn chỉnh đặc trưng cảm xúc khi chuyển bộ dữ liệu"],
  ["PCM", "Interspeech 2025", "Ghép đường cao độ vào model pretrain bằng cross-attention"],
  ["SAILER", "Interspeech 2025", "Hệ thống đơn giản, top đầu SER Challenge 2025"],
  ["emotion2vec", "ACL Findings 2024", "Pretrain tự học cho biểu diễn cảm xúc (bài bổ sung)"],
];
papers.forEach(([t, v, d], i) => {
  const x = M + (i % 3) * 4.1, y = 1.55 + Math.floor(i / 3) * 2.45;
  box(s, x, y, 3.85, 2.2, i === 5 ? "FFFFFF" : HEX.lt2);
  if (i === 5) s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 3.85, h: 2.2, rectRadius: 0.08, fill: { color: "FFFFFF" },
    line: { color: HEX.accent3, width: 1, dashType: "dash" }, objectName: "dashcard" });
  s.addText(t, tb({ x: x + 0.3, y: y + 0.25, w: 3.3, h: 0.5, fontSize: 22, bold: true, color: C.text1 }));
  s.addText(v, tb({ x: x + 0.3, y: y + 0.75, w: 3.3, h: 0.35, fontSize: 13, color: HEX.accent1, bold: true }));
  s.addText(d, tb({ x: x + 0.3, y: y + 1.12, w: 3.3, h: 0.95, fontSize: 14, color: C.text2, valign: "top" }));
});
s.addText("Chọn từ 2.309 bài, 4 nguồn, theo quy tắc chấm điểm có ghi rõ. Chi tiết: literature/report_part1_papers.md",
  tb({ x: M, y: 6.55, w: 12.1, h: 0.4, fontSize: 13, italic: true, color: C.text2 }));
s.addNotes("Mỗi bài đại diện một hướng: mở rộng model đa ngữ liệu, model âm thanh-ngôn ngữ, thích nghi miền, đưa ngữ điệu vào, và hệ thống đơn giản mạnh. Phần trong nước gồm các bài trên ViSEC và danh sách dataset tiếng Việt.");

// 5. Demo --------------------------------------------------------------------
pres.addSection({ title: "Phần 2–3: Demo và ablation" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 2–3: Demo và ablation" });
s.addText("Fine-tune ExHuBERT tốt nhất khi dùng một model", { placeholder: "title" });
s.addChart(pres.charts.BAR, [{ name: "UA", labels: ["emotion2vec\ntầng cuối", "emotion2vec\nTB 8 tầng", "ExHuBERT\nzero-shot",
  "ExHuBERT\nhiệu chỉnh", "ExHuBERT\nprobe", "ExHuBERT\nfine-tune"], values: [0.489, 0.529, 0.387, 0.424, 0.545, 0.595] }], {
  x: M, y: 1.45, w: 8.3, h: 5.2, barDir: "col", chartColors: [HEX.accent3, HEX.accent3, HEX.accent5, HEX.accent5, HEX.accent5, HEX.accent1],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", showLegend: false, valAxisMinVal: 0, valAxisMaxVal: 0.7,
  valAxisLabelFormatCode: "0.0", valGridLine: { color: "DDE2EA", size: 0.5 }, catGridLine: { style: "none" },
  showTitle: true, title: "UA 4 lớp, 5 fold theo người nói (đoán bừa = 0,25)", titleFontSize: 14, titleColor: HEX.dk1,
  ...chartText, objectName: "chart_demo" });
box(s, 9.2, 1.6, 3.5, 4.9, HEX.lt2);
s.addText([
  { text: "Zero-shot đoán 61% câu là giận", options: { bold: true, breakLine: true } },
  { text: "Model nghe giọng tiếng Việt kích động hơn thực tế.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Fine-tune thắng emotion2vec 5/5 fold", options: { bold: true, breakLine: true } },
  { text: "Trung bình +6,6 điểm UA.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Phải chạy fp32", options: { bold: true, breakLine: true } },
  { text: "fp16 làm loss thành NaN ngay epoch 1." },
], tb({ x: 9.5, y: 1.85, w: 2.95, h: 4.4, fontSize: 15, color: C.text1, valign: "top" }));
s.addNotes("Phần 2: chạy code công khai của hai model hướng cảm xúc. ExHuBERT đi qua 4 bước, mức thích nghi tăng dần. Zero-shot rất lệch về giận; hiệu chỉnh không cần nhãn gỡ được một phần; train lại phần phân loại và fine-tune cho kết quả tốt nhất.");

// 6. Split -------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 2–3: Demo và ablation" });
s.addText("Chia theo câu cho điểm cao hơn khoảng 10 điểm", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Chia theo người nói", labels: ["ExHuBERT fine-tune", "Chỉ biết người nói\n(không nghe âm thanh)"], values: [0.595, 0.25] },
  { name: "Chia theo câu", labels: ["ExHuBERT fine-tune", "Chỉ biết người nói\n(không nghe âm thanh)"], values: [0.694, 0.453] },
], { x: M, y: 1.45, w: 7.4, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [HEX.accent4, HEX.accent1],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", showLegend: true, legendPos: "b", legendFontSize: 13,
  legendColor: HEX.dk1, valAxisMinVal: 0, valAxisMaxVal: 0.8, valAxisLabelFormatCode: "0.0", valGridLine: { color: "DDE2EA", size: 0.5 },
  catGridLine: { style: "none" }, showTitle: true, title: "UA trung bình 5 fold", titleFontSize: 14, titleColor: HEX.dk1,
  ...chartText, objectName: "chart_split" });
box(s, 8.4, 1.6, 4.3, 4.9, HEX.lt2);
s.addText([
  { text: "Khi chia theo câu", options: { bold: true, breakLine: true } },
  { text: "99,7% câu test là của người nói đã có trong tập train.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Không nghe âm thanh vẫn đạt 0,45", options: { bold: true, breakLine: true } },
  { text: "Chỉ cần đoán cảm xúc phổ biến nhất của người nói đó.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Phần lớn chênh lệch đến từ speaker 0", options: { bold: true, breakLine: true } },
  { text: "Bỏ speaker 0 thì còn 6,2 điểm (0,677 so với 0,615)." },
], tb({ x: 8.7, y: 1.85, w: 3.75, h: 4.4, fontSize: 15, color: C.text1, valign: "top" }));
s.addNotes("Đây là phát hiện về cách đánh giá. Các bài trước báo cáo 61,7 đến 77,4 khi chia theo câu. Cùng điều kiện đó nhóm đạt 69,4. Nhưng khi gặp người nói mới, con số thật là 59,5.");

// 7. E1 ----------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 2–3: Demo và ablation" });
s.addText("Giọng đọc trung tính có bị nghe thành kích động?", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Nguyên câu", labels: ["FLEURS tiếng Anh", "FLEURS tiếng Việt", "FLEURS Quan Thoại", "VIVOS tiếng Việt"], values: [1.8, 2.8, 4.0, 51.6] },
  { name: "Đoạn 3 giây", labels: ["FLEURS tiếng Anh", "FLEURS tiếng Việt", "FLEURS Quan Thoại", "VIVOS tiếng Việt"], values: [13.5, 24.1, 27.2, 57.0] },
], { x: M, y: 1.45, w: 7.6, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [HEX.accent3, HEX.accent1],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", showLegend: true, legendPos: "b", legendFontSize: 13,
  legendColor: HEX.dk1, valAxisMinVal: 0, valAxisMaxVal: 70, valGridLine: { color: "DDE2EA", size: 0.5 }, catGridLine: { style: "none" },
  showTitle: true, title: "% câu bị ExHuBERT zero-shot xem là kích động cao", titleFontSize: 14, titleColor: HEX.dk1,
  ...chartText, objectName: "chart_e1" });
const e1 = [["Độ dài câu", "ảnh hưởng mạnh nhất: cắt còn 3 giây thì tăng 5–10 lần"],
  ["Thanh điệu", "cùng câu FLEURS: tiếng Việt +10, Quan Thoại +13 điểm so với tiếng Anh"],
  ["Người nói", "VIVOS 57% so với FLEURS 24%; từng người đọc dao động 15–97%"]];
e1.forEach(([h, b], i) => {
  const y = 1.6 + i * 1.65;
  box(s, 8.6, y, 4.1, 1.45, HEX.lt2);
  s.addText(h, tb({ x: 8.85, y: y + 0.15, w: 3.6, h: 0.4, fontSize: 17, bold: true, color: C.text1 }));
  s.addText(b, tb({ x: 8.85, y: y + 0.55, w: 3.6, h: 0.8, fontSize: 14, color: C.text2, valign: "top" }));
});
s.addNotes("Thí nghiệm E1 trả lời vì sao zero-shot đoán quá nhiều câu là giận. Thanh điệu có góp phần nhưng nhỏ hơn độ dài câu và khác biệt người nói. Lưu ý: trong FLEURS mỗi ngôn ngữ do người đọc khác nhau, nên chưa tách riêng được thanh điệu.");

// 8. Ablation ----------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 2–3: Demo và ablation" });
s.addText("Chỉ có ghép hai model là cải thiện rõ", { placeholder: "title" });
const hdr = { bold: true, color: HEX.lt1, fill: { color: HEX.dk1 }, fontSize: 14, valign: "middle" };
const cell = (t, o = {}) => ({ text: t, options: { fontSize: 14, color: HEX.dk1, valign: "middle", ...o } });
const rows = [
  [{ text: "Hệ thống", options: hdr }, { text: "UA", options: { ...hdr, align: "center" } },
    { text: "So với ExHuBERT [KTC 95%]", options: { ...hdr, align: "center" } }, { text: "Fold thắng", options: { ...hdr, align: "center" } }],
  [cell("ExHuBERT fine-tune (mốc)"), cell("0,595", { align: "center" }), cell("—", { align: "center" }), cell("—", { align: "center" })],
  [cell("+ cao độ, chuẩn hoá theo câu (như PCM)"), cell("0,595", { align: "center" }), cell("±0,000 [−0,013; +0,010]", { align: "center" }), cell("3/5", { align: "center" })],
  [cell("+ cao độ CNN, chuẩn hoá theo người nói"), cell("0,603", { align: "center" }), cell("+0,008 [−0,005; +0,023]", { align: "center" }), cell("4/5", { align: "center" })],
  [cell("wav2vec2-base tiếng Anh"), cell("0,568", { align: "center" }), cell("−0,027 [−0,046; −0,009]", { align: "center" }), cell("0/5", { align: "center" })],
  [cell("wav2vec2-base tiếng Việt"), cell("0,599", { align: "center" }), cell("+0,004 [−0,022; +0,036]", { align: "center" }), cell("3/5", { align: "center" })],
  [cell("Ghép ExHuBERT + wav2vec2-vi", { bold: true, color: HEX.accent1 }), cell("0,622", { align: "center", bold: true, color: HEX.accent1 }),
    cell("+0,027 [+0,012; +0,043]", { align: "center", bold: true, color: HEX.accent1 }), cell("5/5", { align: "center", bold: true, color: HEX.accent1 })],
];
s.addTable(rows, { x: M, y: 1.55, w: 12.1, colW: [5.0, 1.4, 3.9, 1.8], rowH: 0.55, border: { type: "solid", color: "DDE2EA", pt: 0.75 },
  fill: { color: "FFFFFF" }, fontFace: "Calibri", objectName: "tbl_ablation" });
const take = [["Cao độ", "không có ý nghĩa thống kê"], ["Pretrain tiếng Việt", "+3,2 UA so với tiếng Anh, 5/5 fold"], ["Hai model bổ sung nhau", "ExHuBERT tốt ở giận; wav2vec2-vi tốt ở bình thường, buồn"]];
take.forEach(([h, b], i) => {
  const x = M + i * 4.1;
  box(s, x, 5.65, 3.85, 1.15, HEX.lt2);
  s.addText(h, tb({ x: x + 0.25, y: 5.75, w: 3.4, h: 0.4, fontSize: 15, bold: true, color: C.text1 }));
  s.addText(b, tb({ x: x + 0.25, y: 6.15, w: 3.4, h: 0.55, fontSize: 13, color: C.text2, valign: "top" }));
});
s.addNotes("Bảng ablation chính, cùng fold, so theo cặp. Khoảng tin cậy chứa 0 nghĩa là chưa đủ bằng chứng. Ghép hai model là cải tiến duy nhất có khoảng tin cậy dương rõ. Lưu ý: quyết định ghép được đưa ra sau khi thấy kết quả từng model.");

// 9. App ---------------------------------------------------------------------
pres.addSection({ title: "Phần 3b: Web app" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 3b: Web app" });
s.addText("Web app vẽ cảm xúc theo thời gian", { placeholder: "title" });
const steps = ["Ghi âm, tải file\nhoặc nói trực tiếp", "Cửa sổ trượt\n3 s, bước 1 s", "ExHuBERT\nfine-tune", "Xác suất 4 cảm xúc\ntheo thời gian", "Cao độ thật\ntô màu cảm xúc"];
steps.forEach((t, i) => {
  const x = M + i * 2.48;
  box(s, x, 1.6, 2.15, 1.35, i === 2 ? HEX.dk1 : HEX.lt2);
  s.addText(t, tb({ x: x + 0.1, y: 1.6, w: 1.95, h: 1.35, fontSize: 14, bold: true, align: "center", valign: "middle",
    color: i === 2 ? HEX.lt1 : HEX.dk1 }));
  if (i < 4) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.19, y: 2.13, w: 0.26, h: 0.28, fill: { color: HEX.accent6 },
    line: { type: "none" }, flipH: false, objectName: `arr${i}` });
});
const appRows = [
  [{ text: "Câu mẫu (neutral → angry → neutral)", options: hdr }, { text: "v1 emotion2vec", options: { ...hdr, align: "center" } },
    { text: "v2 ExHuBERT", options: { ...hdr, align: "center" } }],
  [cell("Speaker 2"), cell("Bắt được đoạn giận", { align: "center" }), cell("Bắt được đoạn giận", { align: "center" })],
  [cell("Speaker 15 (recall angry chỉ 17% với v1)"), cell("Bỏ sót", { align: "center", bold: true, color: HEX.accent1 }),
    cell("Bắt được đoạn giận", { align: "center", bold: true, color: HEX.accent4 })],
];
s.addTable(appRows, { x: M, y: 3.35, w: 7.6, colW: [3.6, 2.0, 2.0], rowH: 0.55, border: { type: "solid", color: "DDE2EA", pt: 0.75 },
  fill: { color: "FFFFFF" }, fontFace: "Calibri", objectName: "tbl_app" });
box(s, 8.6, 3.35, 4.1, 3.3, HEX.lt2);
s.addText([
  { text: "Tab thời gian thực", options: { bold: true, breakLine: true } },
  { text: "Trễ ≤ 1 s với v2, ≤ 0,25 s với v1.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Bài học thiết kế", options: { bold: true, breakLine: true } },
  { text: "Encode cả file một lần nhanh gấp 10 nhưng sai: P(giận) chỉ 0,21. Encode từng cửa sổ: 0,57." },
], tb({ x: 8.85, y: 3.55, w: 3.6, h: 2.9, fontSize: 15, color: C.text1, valign: "top" }));
s.addText("Chạy: cd code && python app.py  →  http://127.0.0.1:7860", tb({ x: M, y: 5.3, w: 7.6, h: 0.4, fontSize: 13, color: C.text2, fontFace: "Courier New" }));
s.addNotes("Demo trực tiếp ở đây: mở app, chạy hai câu mẫu, rồi thử tab thời gian thực. Nói rõ câu mẫu thành công được chọn, không đại diện cho mọi người nói. Ranh giới cảm xúc trễ khoảng 1 giây do cửa sổ 3 giây.");

// 10. Error analysis ---------------------------------------------------------
pres.addSection({ title: "Phần 4: Phân tích sâu" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 4: Phân tích sâu" });
s.addText("Vui là lớp khó nhất: hay bị nghe thành bình thường", { placeholder: "title" });
const cm = [[74.8, 8.7, 11.3, 5.3], [15.4, 45.4, 30.9, 8.4], [15.2, 16.9, 53.4, 14.5], [5.2, 3.2, 21.7, 69.9]];
const names = ["angry", "happy", "neutral", "sad"];
const shade = (v) => (v >= 40 ? HEX.dk1 : v >= 20 ? "8D99AE" : v >= 10 ? "C9D1DD" : "EEF1F6");
const cmRows = [[{ text: "Thật \\ Đoán", options: { ...hdr, fontSize: 13 } },
  ...names.map((c) => ({ text: c, options: { ...hdr, align: "center", fill: { color: EMO[c] } } }))]];
cm.forEach((r, i) => cmRows.push([{ text: names[i], options: { ...hdr, fill: { color: EMO[names[i]] } } },
  ...r.map((v) => ({ text: v.toFixed(1).replace(".", ","), options: { fontSize: 16, bold: v >= 20, align: "center", valign: "middle",
    color: v >= 20 ? HEX.lt1 : HEX.dk1, fill: { color: shade(v) } } }))]));
s.addTable(cmRows, { x: M, y: 1.6, w: 6.6, colW: [1.8, 1.2, 1.2, 1.2, 1.2], rowH: 0.8, border: { type: "solid", color: "FFFFFF", pt: 2 },
  fontFace: "Calibri", objectName: "tbl_cm" });
s.addText("Ma trận nhầm lẫn của bản ghép (%), hàng là nhãn thật", tb({ x: M, y: 5.75, w: 6.6, h: 0.35, fontSize: 12, italic: true, color: C.text2 }));
const err = [["62%", "số lỗi là nhầm mức kích động (vui ↔ bình thường, bình thường ↔ giận)"],
  ["0,543", "UA của ExHuBERT trên câu ≤ 1,5 giây, thấp nhất theo độ dài (câu 2–3 giây: 0,594)"],
  ["0,516", "UA trên speaker 0, so với 0,615 trên những người còn lại"]];
err.forEach(([v, d], i) => {
  const y = 1.6 + i * 1.6;
  box(s, 7.6, y, 5.1, 1.4, HEX.lt2);
  s.addText(v, tb({ x: 7.85, y: y + 0.2, w: 1.5, h: 1.0, fontSize: 30, bold: true, color: HEX.accent1, valign: "middle" }));
  s.addText(d, tb({ x: 9.45, y: y + 0.15, w: 3.05, h: 1.1, fontSize: 14, color: C.text1, valign: "middle" }));
});
s.addNotes("Phần 4 bắt đầu bằng câu hỏi model sai ở đâu. Lỗi tập trung ở mức kích động, ở câu ngắn và ở speaker 0. ExHuBERT còn tự tin quá mức: độ tin cậy trung bình 0,75 nhưng chỉ đúng 58%; bản ghép giảm sai số hiệu chỉnh ECE từ 0,178 xuống 0,089.");

// 11. Padding ----------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 4: Phân tích sâu" });
s.addText("Điểm yếu tìm ra: phần đệm làm lệch câu ngắn", { placeholder: "title" });
s.addText("Câu ngắn hơn 3 giây được đệm số 0, rồi model lấy trung bình cả phần đệm. Đo trên 3 câu ViSEC 1,3–1,5 giây, trọng số pretrain thật: độ giống (cosine) giữa vector khi đệm và khi không đệm.",
  tb({ x: M, y: 1.4, w: 12.1, h: 0.8, fontSize: 16, color: C.text2, valign: "top" }));
const pads = [["ExHuBERT", "0,49–0,97", "1,000", "Truyền mask là sửa hoàn toàn"], ["wav2vec2-vi", "0,08–0,31", "0,89–0,96", "Group norm: phải chạy từng câu, không đệm"]];
pads.forEach(([m, a, b, note], i) => {
  const x = M + i * 6.15;
  box(s, x, 2.45, 5.95, 3.6, HEX.lt2);
  s.addText(m, tb({ x: x + 0.35, y: 2.65, w: 5.2, h: 0.5, fontSize: 22, bold: true, color: C.text1 }));
  s.addText(a, tb({ x: x + 0.35, y: 3.25, w: 2.6, h: 0.9, fontSize: 32, bold: true, color: HEX.accent1 }));
  s.addText("code hiện tại", tb({ x: x + 0.35, y: 4.15, w: 2.6, h: 0.35, fontSize: 13, color: C.text2 }));
  s.addText(b, tb({ x: x + 3.05, y: 3.25, w: 2.6, h: 0.9, fontSize: 32, bold: true, color: HEX.accent4 }));
  s.addText("có mask, bỏ phần đệm", tb({ x: x + 3.05, y: 4.15, w: 2.6, h: 0.35, fontSize: 13, color: C.text2 }));
  s.addText(note, tb({ x: x + 0.35, y: 4.8, w: 5.2, h: 0.9, fontSize: 15, color: C.text1, valign: "top" }));
});
s.addText("Các so sánh ở Phần 3 vẫn công bằng vì mọi model đệm giống nhau. Code sửa và 17 test CPU đã có; mức tăng UA cần chạy lại GPU mới biết.",
  tb({ x: M, y: 6.3, w: 12.1, h: 0.5, fontSize: 14, italic: true, color: C.text2 }));
s.addNotes("Điểm yếu này phát hiện qua phân tích lỗi theo độ dài câu, rồi kiểm chứng trên CPU. Đây là trọng số pretrain; model đã fine-tune có thể đã thích nghi một phần, nên mới nói là điểm yếu cần kiểm chứng, chưa nói là nguyên nhân.");

// 12. Improvements -----------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 4: Phân tích sâu" });
s.addText("Cải tiến: ghép model đạt 0,622, thắng cả 5 fold", { placeholder: "title" });
box(s, M, 1.55, 4.6, 5.0, HEX.dk1);
s.addText("0,622", tb({ x: M + 0.4, y: 1.9, w: 3.9, h: 1.3, fontSize: 66, bold: true, color: HEX.lt1 }));
s.addText("UA khi ghép ExHuBERT với wav2vec2 tiếng Việt", tb({ x: M + 0.4, y: 3.2, w: 3.9, h: 0.8, fontSize: 16, color: HEX.lt2, valign: "top" }));
s.addText("+0,027 [+0,012; +0,043] so với ExHuBERT", tb({ x: M + 0.4, y: 4.2, w: 3.9, h: 0.5, fontSize: 15, bold: true, color: HEX.accent2 }));
s.addText("happy 41,9 → 45,4 · neutral 49,2 → 53,4 · sad 66,6 → 69,9", tb({ x: M + 0.4, y: 4.8, w: 3.9, h: 0.8, fontSize: 14, color: HEX.lt2, valign: "top" }));
const next = [["1", "Gộp frame đúng cách", "Mask cho ExHuBERT, không đệm cho wav2vec2-vi, thử attention pooling. Code và test đã xong."],
  ["2", "Ghép ở mức đặc trưng", "Concatenation, gated fusion, cross-attention, encoder đóng băng để tách tác dụng của fusion."],
  ["3", "Chọn epoch ổn định", "Số epoch cố định cho từng encoder, vì validation nhỏ gần như không dự báo được test."]];
next.forEach(([k, h, b], i) => {
  const y = 1.55 + i * 1.7;
  box(s, 5.6, y, 7.1, 1.5, HEX.lt2);
  s.addShape(pres.shapes.OVAL, { x: 5.85, y: y + 0.45, w: 0.6, h: 0.6, fill: { color: HEX.accent1 }, line: { type: "none" }, objectName: `nx${i}` });
  s.addText(k, tb({ x: 5.85, y: y + 0.45, w: 0.6, h: 0.6, fontSize: 18, bold: true, color: HEX.lt1, align: "center", valign: "middle" }));
  s.addText(h, tb({ x: 6.7, y: y + 0.15, w: 5.8, h: 0.45, fontSize: 18, bold: true, color: C.text1 }));
  s.addText(b, tb({ x: 6.7, y: y + 0.6, w: 5.8, h: 0.8, fontSize: 14, color: C.text2, valign: "top" }));
});
s.addNotes("Cải tiến đã làm: ghép hai model, có ý nghĩa thống kê. Nếu biết chọn đúng model cho từng câu thì tối đa 71%, nên cách ghép còn nhiều chỗ để cải thiện. Ba bước tiếp theo đã có kế hoạch và điểm dừng trong paper/PROPOSAL.md.");

// 13. Conclusion -------------------------------------------------------------
pres.addSection({ title: "Kết luận" });
s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Kết luận" });
s.addText("Kết luận và hướng phát triển", { placeholder: "title" });
s.addText([
  { text: "Với người nói mới, tốt nhất là UA 0,622 (ghép model); chia theo câu như các bài trước thì ExHuBERT đạt 0,694", options: { bullet: true, breakLine: true } },
  { text: "Pretrain tiếng Việt và ghép model giúp; nhánh cao độ chưa giúp", options: { bullet: true, breakLine: true } },
  { text: "Giới hạn: 1 seed, speaker 0 chiếm 42%, phần đệm chưa tối ưu", options: { bullet: true, breakLine: true } },
  { text: "Tiếp theo: chạy cải tiến ở Phần 4, encoder tiếng Việt lớn hơn, app nhiều người nói bằng FastDiar", options: { bullet: true } },
], { placeholder: "body", paraSpaceAfter: 8 });
s.addNotes("Tóm lại ba ý: con số thật khi gặp người nói mới, điều gì giúp và điều gì không, và giới hạn còn lại. Mời thầy và các bạn đặt câu hỏi.");

pres.writeFile({ fileName: OUT }).then(async () => {
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
});
