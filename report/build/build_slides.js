// Slides for the Speech CK final project (Vietnamese SER on ViSEC).
// Every number comes from report/report.md (and through it from code/results/).
// Rebuild: npm install pptxgenjs@3.12.0, then node report/build/build_slides.js report/slides.pptx.
// applyTheme comes from the Claude pptx skill; without it, drop the applyTheme call (colors fall back to Office defaults).
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/Users/nhantt/.claude/skills/synced/8a6c3e14-d477-43ff-bbd5-da79fa0a054b_7d9f625b-a8ba-4755-a7db-200e6892ddea/pptx/scripts/apply_theme.js");

const OUT = process.argv[2];
// Charts are PNGs from make_charts.py (Keynote and the PDF export drop pptxgenjs charts).
const chartPng = (n) => require("path").join(__dirname, "charts", `${n}.png`);
const THEME = {
  name: "ViSEC SER",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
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
// Every text run names its font: Keynote (and so the PDF export) ignores theme fonts and falls back
// to Calibri + Helvetica for Vietnamese letters with two diacritics.
const FONT = "Arial";
const HEX = THEME.colors;
const EMO = { angry: HEX.accent1, happy: HEX.accent2, neutral: HEX.accent3, sad: HEX.accent4 };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Nhận dạng cảm xúc tiếng nói tiếng Việt trên ViSEC";
pres.author = "Trương Thành Nhân, Trần Ngọc Vỹ, Trần Đình Quang";
const C = pres.SchemeColor;
const W = 13.333, M = 0.6;

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", fontFace: FONT, x: M, y: 2.2, w: W - 2 * M, h: 1.6,
      fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", fontFace: FONT, x: M, y: 4.0, w: W - 2 * M, h: 2.9,
      fontSize: 20, color: C.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", fontFace: FONT, x: M, y: 0.35, w: W - 2 * M, h: 0.9,
      fontSize: 34, bold: true, color: C.text1, valign: "middle", align: "left" }, text: "" } },
  ],
  slideNumber: { x: W - 1.0, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: HEX.accent6 },
});

let n = 0;
const tb = (o) => ({ isTextBox: true, margin: 0, fontFace: FONT, objectName: `t${++n}`, ...o });
const box = (slide, x, y, w, h, fill) =>
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, rectRadius: 0.08,
    line: { type: "none" }, objectName: `s${++n}` });
const hdrS = { fontFace: FONT, bold: true, color: "FFFFFF", fill: { color: HEX.dk1 }, fontSize: 13, valign: "middle" };
const cellS = (t, o = {}) => ({ text: t, options: { fontFace: FONT, fontSize: 12, color: HEX.dk1, valign: "middle", ...o } });
const chartText = { catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontFace: "+mn-lt",
  valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  dataLabelFontSize: 12, dataLabelColor: HEX.dk1, titleFontFace: "+mn-lt", legendFontFace: "+mn-lt" };

// 1. Title ------------------------------------------------------------------
pres.addSection({ title: "Mở đầu" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Mở đầu" });
s.addText("Nhận dạng cảm xúc tiếng nói tiếng Việt trên ViSEC", { placeholder: "title" });
s.addText("Đồ án cuối kỳ · Xử lý tiếng nói · MS HCMUS\nTrương Thành Nhân (trưởng nhóm, 25C15053)\nTrần Ngọc Vỹ (25C15069) · Trần Đình Quang (25C11060)", { placeholder: "body" });
[["giận", EMO.angry], ["vui", EMO.happy], ["trung tính", EMO.neutral], ["buồn", EMO.sad]].forEach(([t, c], i) => {
  s.addShape(pres.shapes.OVAL, { x: M + i * 1.9, y: 1.2, w: 0.32, h: 0.32, fill: { color: c }, line: { type: "none" },
    objectName: `dot${i}` });
  s.addText(t, tb({ x: M + i * 1.9 + 0.42, y: 1.2, w: 1.4, h: 0.32, fontSize: 14, color: HEX.lt2, valign: "middle" }));
});
s.addNotes("Giới thiệu đề tài: nhận dạng 4 cảm xúc (giận, vui, trung tính, buồn) từ giọng nói tiếng Việt, trên bộ ViSEC. Bốn màu này dùng thống nhất cho 4 cảm xúc trong toàn bộ slide.");

// 2. Data -------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Mở đầu" });
s.addText("ViSEC: nhỏ và lệch về speaker 0", { placeholder: "title" });
const stats = [["5.280", "câu"], ["147", "người nói"], ["3,18 giờ", "âm thanh"], ["1,94 s", "độ dài trung vị"]];
stats.forEach(([v, l], i) => {
  const x = M + i * 3.07;
  box(s, x, 1.55, 2.85, 1.6, HEX.lt2);
  s.addText(v, tb({ x: x + 0.25, y: 1.7, w: 2.4, h: 0.85, fontSize: 36, bold: true, color: C.text1 }));
  s.addText(l, tb({ x: x + 0.25, y: 2.55, w: 2.4, h: 0.4, fontSize: 15, color: C.text2 }));
});
box(s, M, 3.55, 6.0, 2.9, HEX.dk1);
s.addText("42%", tb({ x: M + 0.35, y: 3.75, w: 5.3, h: 1.1, fontSize: 60, bold: true, color: HEX.accent1 }));
s.addText("số câu mang mã speaker 0 (2.217 câu, nữ, giọng miền Nam). 58% số câu giận cũng mang mã này. Chưa xác minh đây là một người.",
  tb({ x: M + 0.35, y: 4.9, w: 5.3, h: 1.3, fontSize: 16, color: HEX.lt1, valign: "top" }));
s.addImage({ path: chartPng("classes"), x: 7.0, y: 3.55, w: 5.7, h: 2.9, objectName: "chart_classes" });
s.addText("Thêm nữa: 75/147 người nói chỉ có 1–2 cảm xúc, nên cảm xúc liên quan chặt với danh tính người nói.",
  tb({ x: M, y: 6.6, w: 11.5, h: 0.4, fontSize: 14, italic: true, color: C.text2 }));
s.addNotes("ViSEC là bộ cảm xúc tiếng Việt công khai lớn nhất nhưng chỉ 3 giờ. Điểm quan trọng nhất: speaker 0 chiếm 42% số câu và 58% số câu giận. Chưa xác minh speaker 0 là một người hay nhiều người bị gộp chung một mã, nên gọi chung là \"speaker 0\". Điều này ảnh hưởng cả cách chia dữ liệu lẫn cách đọc kết quả, nên nhóm báo thêm số khi bỏ speaker 0.");

// 3. Evaluation --------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Mở đầu" });
s.addText("Đánh giá trên người nói chưa từng gặp", { placeholder: "title" });
const cols = [
  ["Chia theo người nói", "5 fold, StratifiedGroupKFold. Người nói trong tập test không có trong tập train. File fold cố định, mọi model dùng chung.", HEX.accent4],
  ["Chỉ số UA", "Trung bình recall của 4 lớp. Đoán bừa hoặc đoán một lớp đều được 0,25, bất kể tỷ lệ lớp.", HEX.accent5],
  ["So sánh theo cặp", "Cùng fold, so chênh lệch UA gộp và đếm số fold thắng. Khoảng tin cậy 95% bằng bootstrap theo người nói, 1.000 lần.", HEX.accent1],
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
s.addNotes("Nhóm chọn đánh giá khó hơn các bài trước: người nói ở tập test chưa từng xuất hiện khi train. Đây là điều kiện giống thực tế khi app gặp người dùng mới. Từ Phần 2 đến 4.4 mỗi cấu hình chạy 1 seed; KTC theo người nói không đo độ dao động khi train lại. Với 5 fold, thắng 5/5 cũng chỉ cho p = 0,0625, nên nhóm viết \"KTC không chứa 0\" thay cho \"có ý nghĩa thống kê\".");

// 4. Papers ------------------------------------------------------------------
pres.addSection({ title: "Phần 1: Bài báo" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 1: Bài báo" });
s.addText("Năm hướng tiếp cận (5 bài + 1 bài bổ sung)", { placeholder: "title" });
const papers = [
  ["ExHuBERT", "Interspeech 2024", "HuBERT-Large fine-tune trên 37 bộ cảm xúc, rồi nhân đôi tầng (cả trọng số) lên 48 tầng"],
  ["EmotionThinker", "ICLR 2026", "Model âm thanh–ngôn ngữ suy luận cảm xúc, học tăng cường, tăng cường ngữ điệu"],
  ["Emo-DNA", "ACM MM 2023", "Tách và căn chỉnh đặc trưng cảm xúc khi chuyển bộ dữ liệu"],
  ["PCM", "Interspeech 2025", "Ghép đường cao độ vào model pretrain bằng cross-attention"],
  ["SAILER", "Interspeech 2025", "Hệ thống đơn giản, hạng 2 task 1 SER Challenge 2025"],
  ["emotion2vec", "Findings of ACL 2024", "Pretrain tự học cho biểu diễn cảm xúc (bài bổ sung)"],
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
s.addText("Tìm 2 lần, 5 nguồn (lần 1: 196 bài, 13 hướng; lần 2: 2.309 bài), chọn theo quy tắc ghi rõ. Chi tiết: literature/report_part1_papers.md",
  tb({ x: M, y: 6.55, w: 12.1, h: 0.4, fontSize: 13, italic: true, color: C.text2 }));
s.addNotes("Mỗi bài đại diện một hướng: mở rộng model đa ngữ liệu, model âm thanh-ngôn ngữ, thích nghi miền, đưa ngữ điệu vào, và hệ thống đơn giản mạnh. ExHuBERT: mỗi tầng được nhân đôi cùng trọng số của nó; tầng gốc đóng băng, chỉ tầng bản sao được fine-tune; chỉ lớp Zero Linear Layer cuối tầng bản sao khởi tạo bằng 0, nên lúc đầu model mở rộng cho đầu ra giống hệt model gốc. Đầu ra 6 ô: 2 mức kích động × 3 mức cảm xúc. Lần tìm thứ 2 có 8 truy vấn Semantic Scholar bị lỗi HTTP 429 nên có thể sót bài. Emo-DNA (2023) nằm ngoài khung đếm 2024–2026 nhưng vẫn trong khung 3–5 năm của đề. Phần trong nước gồm các bài trên ViSEC và danh sách dataset tiếng Việt.");

// 4b. Pros/cons and domestic work (report Part 1, 1.5 and 1.6) -----------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 1: Bài báo" });
s.addText("Ưu, nhược điểm và kết quả trong nước", { placeholder: "title" });
const pc = [
  ["ExHuBERT", "Model đa ngữ liệu lớn nhất công khai; ablation rõ", "Phần lớn mức tăng do dữ liệu; 1 seed; không rõ cách chia 6 bộ test"],
  ["EmotionThinker", "Giải thích được; đo được LLM giọng nói nghe ngữ điệu kém", "IEMOCAP/MELD có trong train; GPT-4o vừa tạo dữ liệu vừa chấm"],
  ["Emo-DNA", "3 lần chạy, có độ lệch; chạy được trên CPU; có code", "Chỉ MFCC, nhãn nhị phân; transductive"],
  ["PCM", "Đơn giản, gắn được vào model pretrain; chia theo người nói", "1 seed; 2/3 biến thể thua mốc trên MSP-Podcast; chưa thử ngôn ngữ thanh điệu"],
  ["SAILER", "Test kín, chia theo người nói: bằng chứng mạnh nhất", "Ablation trên development, 1 seed; cần ASR"],
  ["emotion2vec", "Đóng băng + tuyến tính đã mạnh; nhiều tác vụ", "IEMOCAP có trong dữ liệu pretrain; nhiều bộ chia theo câu"],
];
const pcRows = [[{ text: "Bài", options: hdrS }, { text: "Ưu điểm", options: hdrS }, { text: "Nhược điểm", options: hdrS }],
  ...pc.map(([t, a, b]) => [cellS(t, { bold: true }), cellS(a), cellS(b)])];
s.addTable(pcRows, { x: M, y: 1.4, w: 12.1, colW: [1.9, 4.6, 5.6], rowH: 0.42, border: { type: "solid", color: "DDE2EA", pt: 0.75 },
  fill: { color: "FFFFFF" }, fontFace: "Arial", objectName: "tbl_proscons" });
const dom = [["72,7", "Pitch-fusion (ICASSP 2024)", "chia 80/10/10 theo câu"], ["77,4", "EmoDim (Information Sciences)", "cách chia chưa kiểm được"],
  ["69,4 / 59,5", "Nhóm: ExHuBERT fine-tune", "chia theo câu / theo người nói"]];
dom.forEach(([v, t, d], i) => {
  const x = M + i * 4.1;
  box(s, x, 4.75, 3.85, 1.55, i === 2 ? HEX.dk1 : HEX.lt2);
  const fg = i === 2 ? HEX.lt1 : HEX.dk1;
  s.addText(v, tb({ x: x + 0.25, y: 4.85, w: 3.4, h: 0.6, fontSize: 26, bold: true, color: i === 2 ? HEX.accent2 : HEX.accent1 }));
  s.addText(t, tb({ x: x + 0.25, y: 5.45, w: 3.4, h: 0.35, fontSize: 14, bold: true, color: fg }));
  s.addText(d, tb({ x: x + 0.25, y: 5.8, w: 3.4, h: 0.35, fontSize: 13, color: fg }));
});
s.addText("UA 4 lớp trên ViSEC. Chưa bài nào đánh giá ViSEC theo người nói; chia theo câu, nhóm ở cùng cỡ với các số đã công bố.",
  tb({ x: M, y: 6.45, w: 12.1, h: 0.45, fontSize: 13, italic: true, color: C.text2 }));
s.addNotes("Bảng ưu/nhược rút gọn từ mục 1.5. Bài có bằng chứng mạnh nhất là SAILER vì test kín và chia theo người nói. Phần trong nước: bài đạt chuẩn venue là EmoDim (Q1) nhưng không có toàn văn mở, nên chỉ phân tích ở mức thông tin công khai; Pitch-fusion là bài gốc của ViSEC, hạng B nên không tính vào 5 bài. Số 72,7 của Pitch-fusion lấy từ bài khác trích lại, mốc không có cao độ là 61,7. Hai số đã công bố đều chia theo câu hoặc chưa rõ cách chia; khi chia theo câu nhóm đạt 69,4, khi gặp người nói mới là 59,5. Khác fold, khác seed, khác model, nên không kết luận bên nào tốt hơn.");

// 5. Demo --------------------------------------------------------------------
pres.addSection({ title: "Phần 2–3: Demo và ablation" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 2–3: Demo và ablation" });
s.addText("Fine-tune vượt xa zero-shot và linear probe", { placeholder: "title" });
s.addImage({ path: chartPng("demo"), x: M, y: 1.45, w: 8.3, h: 5.2, objectName: "chart_demo" });
box(s, 9.2, 1.6, 3.5, 4.9, HEX.lt2);
s.addText([
  { text: "Zero-shot đoán 61% câu là giận", options: { bold: true, breakLine: true } },
  { text: "81,7% câu bị đoán kích động cao (thật: 51,0%), không nặng hơn ở câu ngắn.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Fine-tune thắng emotion2vec 5/5 fold", options: { bold: true, breakLine: true } },
  { text: "Trung bình +6,6 điểm UA theo fold.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Phải chạy fp32", options: { bold: true, breakLine: true } },
  { text: "fp16 làm loss thành NaN ngay epoch 1." },
], tb({ x: 9.5, y: 1.85, w: 2.95, h: 4.4, fontSize: 15, color: C.text1, valign: "top" }));
s.addNotes("Phần 2: chạy code công khai của hai model hướng cảm xúc. ExHuBERT đi qua 4 bước, mức thích nghi tăng dần. Zero-shot ánh xạ 6 ô (2 mức kích động × 3 mức cảm xúc) về 4 lớp và rất lệch về giận; hiệu chỉnh không cần nhãn gỡ được một phần; train lại phần phân loại rồi fine-tune (train 24 tầng mở rộng, giữ nguyên 24 tầng gốc) cho kết quả tốt nhất trong 4 cách. Số trên biểu đồ là UA trung bình fold. Cột emotion2vec trung bình 8 tầng được chọn sau khi nhìn chính các fold test, nên là số lạc quan.");

// 6. Split -------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 2–3: Demo và ablation" });
s.addText("Chia theo câu cho điểm cao hơn: +0,117 UA gộp", { placeholder: "title" });
s.addImage({ path: chartPng("split"), x: M, y: 1.45, w: 7.5, h: 5.2, objectName: "chart_split" });
box(s, 8.4, 1.6, 4.3, 4.9, HEX.lt2);
s.addText([
  { text: "Khi chia theo câu", options: { bold: true, breakLine: true } },
  { text: "99,8% câu test là của người nói đã có trong tập train.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Không nghe âm thanh vẫn đạt 0,453", options: { bold: true, breakLine: true } },
  { text: "Chỉ cần đoán cảm xúc phổ biến nhất của người nói đó. Chia theo người nói: 0,25 (TB fold).", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Speaker 0 giải thích tối đa 47%", options: { bold: true, breakLine: true } },
  { text: "Bỏ speaker 0 vẫn còn +0,062 (0,677 so với 0,615).", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Hai cách tính", options: { bold: true, breakLine: true } },
  { text: "+0,117 UA gộp; +0,099 theo trung bình fold (biểu đồ)." },
], tb({ x: 8.7, y: 1.85, w: 3.75, h: 4.4, fontSize: 15, color: C.text1, valign: "top" }));
s.addNotes("Đây là phát hiện về cách đánh giá. Các bài trước báo cáo 72,7 và 77,4, chia theo câu hoặc không công bố cách chia. Cùng điều kiện chia theo câu, nhóm đạt 69,4; khi gặp người nói mới là 59,5 (trung bình fold). Chênh lệch là +0,117 UA gộp (+0,099 theo trung bình fold). Bỏ speaker 0 vẫn còn +0,062, nên đây là ước lượng chính; speaker 0 chỉ giải thích tối đa 47%. Biến gây nhiễu: khi chia theo người nói, model của fold 0 chỉ train trên 2.590 câu, vì speaker 0 nằm hết ở tập test.");

// 7. E1 ----------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 2–3: Demo và ablation" });
s.addText("Zero-shot có nghe giọng đọc thành kích động?", { placeholder: "title" });
s.addImage({ path: chartPng("e1"), x: M, y: 1.45, w: 7.5, h: 5.2, objectName: "chart_e1" });
const e1 = [["Độ dài câu", "trên FLEURS: nguyên câu 2–4% bị xem là kích động, cắt còn 3 giây thì 13–27%"],
  ["Ngôn ngữ", "chỉ lệch ở đoạn 3 giây (vi − en +0,10); nguyên câu: +0,004 [−0,015; +0,022]"],
  ["Người nói", "đoạn 3 giây: VIVOS 57%, FLEURS-vi 24%; từng người đọc dao động 15–97%"]];
e1.forEach(([h, b], i) => {
  const y = 1.6 + i * 1.65;
  box(s, 8.6, y, 4.1, 1.45, HEX.lt2);
  s.addText(h, tb({ x: 8.85, y: y + 0.15, w: 3.6, h: 0.4, fontSize: 17, bold: true, color: C.text1 }));
  s.addText(b, tb({ x: 8.85, y: y + 0.55, w: 3.6, h: 0.8, fontSize: 14, color: C.text2, valign: "top" }));
});
s.addText("Sau fine-tune, ExHuBERT đoán 49,6% câu là kích động cao (thật: 51,0%).",
  tb({ x: 8.85, y: 6.45, w: 3.85, h: 0.5, fontSize: 13, italic: true, color: C.text2, valign: "top" }));
s.addNotes("E1 đo ExHuBERT zero-shot trên giọng đọc trung tính: VIVOS, và cùng 149 câu FLEURS đọc bằng 3 ngôn ngữ. Độ dài đoạn nghe ảnh hưởng mạnh nhất. Chênh lệch giữa các ngôn ngữ chỉ có ở đoạn 3 giây; nghe nguyên câu thì gần bằng 0. Mỗi ngôn ngữ trong FLEURS do người đọc khác nhau thu âm, nên đây chưa phải bằng chứng về thanh điệu. Sau fine-tune trên ViSEC, model đoán 49,6% câu là kích động cao, gần tỉ lệ thật 51,0%, nên E1 không giải thích được lỗi của model đã fine-tune.");

// 8. Ablation ----------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 2–3: Demo và ablation" });
s.addText("Ghép model hơn ExHuBERT, chưa chắc hơn wav2vec2-vi", { placeholder: "title" });
const hdr = { fontFace: FONT, bold: true, color: HEX.lt1, fill: { color: HEX.dk1 }, fontSize: 14, valign: "middle" };
const cell = (t, o = {}) => ({ text: t, options: { fontFace: FONT, fontSize: 14, color: HEX.dk1, valign: "middle", ...o } });
const rows = [
  [{ text: "Hệ thống (bản 1 seed)", options: hdr }, { text: "UA", options: { ...hdr, align: "center" } },
    { text: "Δ UA gộp vs ExHuBERT [KTC 95%]", options: { ...hdr, align: "center" } }, { text: "Fold thắng", options: { ...hdr, align: "center" } }],
  [cell("ExHuBERT fine-tune (mốc)"), cell("0,595", { align: "center" }), cell("—", { align: "center" }), cell("—", { align: "center" })],
  [cell("+ cao độ tuyến tính, chuẩn hoá theo câu (như PCM)"), cell("0,595", { align: "center" }), cell("−0,003 [−0,013; +0,010]", { align: "center" }), cell("3/5", { align: "center" })],
  [cell("+ cao độ CNN, chuẩn hoá theo câu"), cell("0,595", { align: "center" }), cell("−0,002 [−0,016; +0,013]", { align: "center" }), cell("2/5", { align: "center" })],
  [cell("+ cao độ CNN, chuẩn hoá theo người nói"), cell("0,603", { align: "center" }), cell("+0,005 [−0,005; +0,023]", { align: "center" }), cell("4/5", { align: "center" })],
  [cell("wav2vec2-base tiếng Anh"), cell("0,568", { align: "center" }), cell("−0,026 [−0,046; −0,009]", { align: "center" }), cell("0/5", { align: "center" })],
  [cell("wav2vec2-base tiếng Việt"), cell("0,599", { align: "center" }), cell("+0,018 [−0,022; +0,036]", { align: "center" }), cell("3/5", { align: "center" })],
  [cell("Ghép ExHuBERT + wav2vec2-vi", { bold: true, color: HEX.accent1 }), cell("0,622", { align: "center", bold: true, color: HEX.accent1 }),
    cell("+0,032 [+0,012; +0,043]", { align: "center", bold: true, color: HEX.accent1 }), cell("5/5", { align: "center", bold: true, color: HEX.accent1 })],
  [cell("Ghép, so với wav2vec2-vi (model đơn tốt hơn)"), cell("—", { align: "center" }), cell("+0,014 [−0,001; +0,041]", { align: "center" }), cell("4/5", { align: "center" })],
];
s.addTable(rows, { x: M, y: 1.55, w: 12.1, colW: [5.0, 1.4, 3.9, 1.8], rowH: 0.42, border: { type: "solid", color: "DDE2EA", pt: 0.75 },
  fill: { color: "FFFFFF" }, fontFace: "Arial", objectName: "tbl_ablation" });
const take = [["Cao độ", "KTC chứa 0 ở cả 3 biến thể"], ["Pretrain tiếng Việt", "+0,044 so với tiếng Anh (5/5 fold). So với ExHuBERT: dương ở 5 seed nhưng KTC chứa 0 ở 4 seed, train 9 so với 4 epoch: chỉ nói được là không kém."], ["Chạy lại 3 seed", "Frame đã sửa, epoch cố định: hơn wav2vec2-vi ở mọi seed (+0,003 / +0,016 / +0,022), nhưng không hơn rõ bản ghép 2 seed vi (+0,004, KTC chứa 0)."]];
take.forEach(([h, b], i) => {
  const x = M + i * 4.1;
  box(s, x, 5.5, 3.85, 1.42, HEX.lt2);
  s.addText(h, tb({ x: x + 0.25, y: 5.58, w: 3.4, h: 0.4, fontSize: 15, bold: true, color: C.text1 }));
  s.addText(b, tb({ x: x + 0.25, y: 5.97, w: 3.4, h: 0.9, fontSize: 13, color: C.text2, valign: "top" }));
});
s.addNotes("Bảng ablation chính, bản 1 seed (cách gộp frame cũ, chọn epoch theo validation), cùng fold, so theo cặp. KTC chứa 0 nghĩa là chưa đủ bằng chứng. Bản ghép hơn ExHuBERT +0,032 (KTC không chứa 0, 5/5 fold), nhưng mốc đúng là model đơn tốt hơn: so với wav2vec2-vi chỉ +0,014 [−0,001; +0,041], 4/5 fold, thua ở fold 0. Ô cuối là lần chạy khác: 3 seed, gộp frame đã sửa, số epoch cố định; +0,003 của seed 42 ở đó không mâu thuẫn với +0,014 vì là hai lần chạy với công thức train khác nhau. Bản ghép hơn wav2vec2-vi ở cả 3 seed (+0,003 / +0,016 / +0,022). Nhưng ghép 2 seed của chính wav2vec2-vi đã tăng +0,009 so với một lần chạy; so thẳng hai bản ghép cùng cỡ (5 seed, hậu kiểm), bản ghép ExHuBERT + vi chỉ hơn bản ghép 2 seed vi +0,004 [−0,004; +0,021]. Vì vậy chưa tách được phần do hai encoder khác nhau với phần do lấy trung bình hai model. wav2vec2-vi ngang ExHuBERT ở 1 seed (+0,018 [−0,022; +0,036]); ở 3 seed hơn ở 2 seed và gần hoà ở seed 2 (+0,030 / +0,018 / +0,000). Pretrain tiếng Việt hơn tiếng Anh, nhưng hai checkpoint khác cả lượng dữ liệu (13.000 so với 960 giờ). Quyết định ghép được đưa ra sau khi thấy kết quả từng model.");

// 9. App ---------------------------------------------------------------------
pres.addSection({ title: "Phần 3b: Web app" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 3b: Web app" });
s.addText("Web app vẽ cảm xúc theo thời gian", { placeholder: "title" });
const steps = ["Ghi âm, tải file\nhoặc nói trực tiếp", "Cửa sổ 2 s (v1)\nhoặc 3 s (v2),\nbỏ đoạn im lặng", "emotion2vec\n(mặc định)\nhoặc ExHuBERT", "Xác suất 4 cảm xúc\ntheo thời gian", "Cao độ thật\ntô màu cảm xúc"];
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
  [cell("Speaker 15 (classifier app: 2/18 câu angry)"), cell("Bỏ sót", { align: "center", bold: true, color: HEX.accent1 }),
    cell("Bắt được đoạn giận", { align: "center", bold: true, color: HEX.accent4 })],
];
s.addTable(appRows, { x: M, y: 3.35, w: 7.6, colW: [3.6, 2.0, 2.0], rowH: 0.55, border: { type: "solid", color: "DDE2EA", pt: 0.75 },
  fill: { color: "FFFFFF" }, fontFace: "Arial", objectName: "tbl_app" });
box(s, 8.6, 3.35, 4.1, 3.3, HEX.lt2);
s.addText([
  { text: "Tab thời gian thực", options: { bold: true, breakLine: true } },
  { text: "Chấm mỗi 1 s, mọi chế độ.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Vì sao mặc định emotion2vec", options: { bold: true, breakLine: true } },
  { text: "304 câu ViSEC app chưa thấy: ExHuBERT UA cao hơn (0,616 so với 0,540) nhưng sai mà rất chắc chắn ở 9,5% số câu, emotion2vec 1,3%. Ghi âm thật: ExHuBERT sai cả 2 câu có nhãn.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Bài học thiết kế", options: { bold: true, breakLine: true } },
  { text: "Encode riêng từng cửa sổ." },
], tb({ x: 8.85, y: 3.55, w: 3.6, h: 2.9, fontSize: 15, color: C.text1, valign: "top" }));
s.addText("Chạy: cd code && python app.py  →  http://127.0.0.1:7860", tb({ x: M, y: 5.3, w: 7.6, h: 0.4, fontSize: 13, color: C.text2, fontFace: "Arial" }));
s.addText("Đã sửa 29/11: file im lặng hoặc chỉ có tiếng ồn nhỏ thì app báo \"Không phát hiện tiếng nói\", không còn gán cảm xúc.",
  tb({ x: M, y: 5.85, w: 7.6, h: 0.7, fontSize: 13, color: C.text2, fontFace: "Arial" }));
s.addNotes("Demo trực tiếp ở đây: mở app, chạy hai câu mẫu, rồi thử tab thời gian thực. Nói rõ câu mẫu thành công được chọn, không đại diện cho mọi người nói. Độ trễ chưa đo; ước lượng ranh giới cảm xúc lệch khoảng ±1,25 giây với v1 và ±2,5 giây với v2. App mặc định emotion2vec (v1, cửa sổ 2 giây); ExHuBERT (v2, cửa sổ 3 giây) là tuỳ chọn. v2 giữ nguyên 24 tầng gốc, chỉ train 24 tầng mở rộng, projector và đầu phân loại. Mới thử 2 ghi âm thật có nhãn, câu 75 gần như hoà, nên đây là dấu hiệu yếu, chưa phải kết luận. Classifier của app chỉ nhận đúng 2/18 câu angry của speaker 15 (23/28 với speaker 2), nên ca thất bại khớp với điểm yếu của v1 trên người nói này. Trên 304 câu ngắn của hai người nói mẫu, v2 có UA cao hơn v1 (+0,077, KTC theo câu [+0,007; +0,150]) nhưng sai mà rất chắc chắn nhiều hơn hẳn; hiệu chỉnh nhiệt độ (slide 14) xử lý đúng lỗi này.");

// 10. Error analysis ---------------------------------------------------------
pres.addSection({ title: "Phần 4: Phân tích sâu" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 4: Phân tích sâu" });
s.addText("Vui là lớp khó nhất: hay bị nghe thành trung tính", { placeholder: "title" });
// ExHuBERT fine-tune (report 4.1; code/results/report_recheck.md B1)
const cm = [[72.8, 10.5, 11.2, 5.5], [19.2, 41.9, 30.5, 8.5], [18.6, 16.2, 49.2, 15.9], [6.5, 4.8, 22.1, 66.6]];
const names = ["angry", "happy", "neutral", "sad"];
const shade = (v) => (v >= 40 ? HEX.dk1 : v >= 20 ? "8D99AE" : v >= 10 ? "C9D1DD" : "EEF1F6");
const cmRows = [[{ text: "Thật \\ Đoán", options: { ...hdr, fontSize: 13 } },
  ...names.map((c) => ({ text: c, options: { ...hdr, align: "center", fill: { color: EMO[c] } } }))]];
cm.forEach((r, i) => cmRows.push([{ text: names[i], options: { ...hdr, fill: { color: EMO[names[i]] } } },
  ...r.map((v) => ({ text: v.toFixed(1).replace(".", ","), options: { fontFace: FONT, fontSize: 16, bold: v >= 20, align: "center", valign: "middle",
    color: v >= 20 ? HEX.lt1 : HEX.dk1, fill: { color: shade(v) } } }))]));
s.addTable(cmRows, { x: M, y: 1.6, w: 6.6, colW: [1.8, 1.2, 1.2, 1.2, 1.2], rowH: 0.8, border: { type: "solid", color: "FFFFFF", pt: 2 },
  fontFace: "Arial", objectName: "tbl_cm" });
s.addText("Ma trận nhầm lẫn của ExHuBERT fine-tune (%), hàng là nhãn thật", tb({ x: M, y: 5.75, w: 6.6, h: 0.35, fontSize: 12, italic: true, color: C.text2 }));
const err = [["61%", "số lỗi là nhầm mức kích động; sai ngẫu nhiên cũng ra 67%, nên không bất thường"],
  ["0,543", "UA trên câu ≤ 1,5 giây; bỏ speaker 0 thì không còn kém rõ so với câu dài hơn"],
  ["0,516", "UA trên speaker 0 (yếu ở happy, neutral), so với 0,615 trên những người còn lại"]];
err.forEach(([v, d], i) => {
  const y = 1.6 + i * 1.6;
  box(s, 7.6, y, 5.1, 1.4, HEX.lt2);
  s.addText(v, tb({ x: 7.85, y: y + 0.2, w: 1.5, h: 1.0, fontSize: 30, bold: true, color: HEX.accent1, valign: "middle" }));
  s.addText(d, tb({ x: 9.45, y: y + 0.15, w: 3.05, h: 1.1, fontSize: 14, color: C.text1, valign: "middle" }));
});
s.addNotes("Phần 4 bắt đầu bằng câu hỏi model sai ở đâu. Happy là lớp yếu nhất: 31% câu happy bị đoán thành neutral, 19% thành angry. 61% lỗi là nhầm mức kích động, nhưng sai ngẫu nhiên sang 3 lớp còn lại cũng cho 2/3, nên không cho thấy model yếu riêng ở trục kích động. Gần một nửa số câu ≤ 1,5 giây là của speaker 0; bỏ speaker 0 thì câu ngắn không còn yếu rõ. Speaker 0 thấp chủ yếu vì happy và neutral, không phải angry. ExHuBERT tự tin quá mức: độ tin cậy trung bình 0,75 nhưng accuracy chỉ 0,58 (ECE 0,178). Bản ghép có ECE 0,089, nhưng một phần là cơ học: ghép với wav2vec2-en cũng giảm ECE còn 0,121.");

// 11. Padding ----------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 4: Phân tích sâu" });
s.addText("Phần đệm làm biểu diễn câu ngắn khác đi", { placeholder: "title" });
s.addText("Câu ngắn hơn 3 giây được đệm số 0, rồi model lấy trung bình cả phần đệm. Đo trên 3 câu ViSEC 1,3–1,5 giây, trọng số pretrain thật: độ giống (cosine) giữa vector khi đệm và khi không đệm.",
  tb({ x: M, y: 1.4, w: 12.1, h: 0.8, fontSize: 16, color: C.text2, valign: "top" }));
const pads = [["ExHuBERT", "0,49–0,97", "1,000", "Truyền mask: vector giống hệt bản không đệm"], ["wav2vec2-vi", "0,08–0,31", "0,89–0,96", "Group norm: phải chạy từng câu, không đệm"]];
pads.forEach(([m, a, b, note], i) => {
  const x = M + i * 6.15;
  box(s, x, 2.45, 5.95, 3.6, HEX.lt2);
  s.addText(m, tb({ x: x + 0.35, y: 2.65, w: 5.2, h: 0.5, fontSize: 22, bold: true, color: C.text1 }));
  s.addText(a, tb({ x: x + 0.35, y: 3.25, w: 2.6, h: 0.9, fontSize: 32, bold: true, color: HEX.accent1 }));
  s.addText("đệm, trung bình mọi frame", tb({ x: x + 0.35, y: 4.15, w: 2.6, h: 0.35, fontSize: 13, color: C.text2 }));
  s.addText(b, tb({ x: x + 3.05, y: 3.25, w: 2.6, h: 0.9, fontSize: 32, bold: true, color: HEX.accent4 }));
  s.addText("có mask, bỏ phần đệm", tb({ x: x + 3.05, y: 4.15, w: 2.6, h: 0.35, fontSize: 13, color: C.text2 }));
  s.addText(note, tb({ x: x + 0.35, y: 4.8, w: 5.2, h: 0.9, fontSize: 15, color: C.text1, valign: "top" }));
});
s.addText("Mới đo được biểu diễn khác đi, chưa phải kém đi. Sửa phần đệm và chạy 3 seed: UA không tăng nhất quán (ExHuBERT +0,004 / +0,012 / +0,018; wav2vec2-vi +0,018 / +0,005 / −0,011).",
  tb({ x: M, y: 6.3, w: 12.1, h: 0.5, fontSize: 14, italic: true, color: C.text2 }));
s.addNotes("Cơ chế này được phát hiện khi phân tích lỗi theo độ dài câu, rồi kiểm chứng trên CPU với trọng số pretrain, trên 3 câu. Model card ExHuBERT yêu cầu đệm đủ 3 giây, và model fine-tune cũng được train với cùng kiểu đệm nên có thể đã thích nghi. Phần đệm tác động khác nhau theo encoder, nên so sánh ExHuBERT với wav2vec2 ở Phần 3 có thể bị ảnh hưởng; chỉ cặp wav2vec2-vi/wav2vec2-en chịu cùng một kiểu tác động. Hai bằng chứng ngược: bỏ speaker 0 thì câu ngắn không còn yếu rõ; wav2vec2-vi bị lệch nhiều hơn mà ở câu ngắn lại tốt hơn ExHuBERT (0,560 so với 0,543). Với ExHuBERT, bản có mask dương ở cả 3 seed khi tính toàn bộ, nhưng âm ở seed 2 khi bỏ speaker 0, nên chưa qua quy tắc kết luận.");

// 12. Improvements -----------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 4: Phân tích sâu" });
s.addText("Ghép hai model: tăng nhỏ, chưa rõ do khác encoder", { placeholder: "title" });
box(s, M, 1.55, 4.6, 5.0, HEX.dk1);
s.addText("0,622", tb({ x: M + 0.4, y: 1.9, w: 3.9, h: 1.3, fontSize: 66, bold: true, color: HEX.lt1 }));
s.addText("UA (1 seed, TB fold) khi ghép ExHuBERT với wav2vec2 tiếng Việt", tb({ x: M + 0.4, y: 3.2, w: 3.9, h: 0.8, fontSize: 16, color: HEX.lt2, valign: "top" }));
s.addText("+0,032 so với ExHuBERT; chỉ +0,014 [−0,001; +0,041], 4/5 fold so với wav2vec2-vi", tb({ x: M + 0.4, y: 3.95, w: 3.9, h: 0.8, fontSize: 15, bold: true, color: HEX.accent2 }));
s.addText("Recall so với wav2vec2-vi: happy 0,408 → 0,454, neutral 0,560 → 0,534", tb({ x: M + 0.4, y: 4.9, w: 3.9, h: 0.8, fontSize: 14, color: HEX.lt2, valign: "top" }));
s.addText("3 seed: 0,606 ± 0,008 UA gộp", tb({ x: M + 0.4, y: 5.75, w: 3.9, h: 0.5, fontSize: 15, bold: true, color: HEX.accent2 }));
const next = [["1", "3 seed: hơn model đơn ở mọi seed", "Ghép − wav2vec2-vi: +0,003 / +0,016 / +0,022. Nhưng không hơn rõ bản ghép 2 seed wav2vec2-vi: +0,004 [−0,004; +0,021] (5 seed, hậu kiểm)."],
  ["2", "Cách ghép phức tạp hơn: không hơn", "Ghép đặc trưng (nối embedding + MLP), trung bình có trọng số, stacking, router: không hơn trung bình xác suất."],
  ["3", "Sửa phần đệm: chưa nhất quán", "ExHuBERT có xu hướng tăng (+0,004 / +0,012 / +0,018) nhưng chưa qua quy tắc; wav2vec2-vi đổi dấu theo seed."]];
next.forEach(([k, h, b], i) => {
  const y = 1.55 + i * 1.7;
  box(s, 5.6, y, 7.1, 1.5, HEX.lt2);
  s.addShape(pres.shapes.OVAL, { x: 5.85, y: y + 0.45, w: 0.6, h: 0.6, fill: { color: HEX.accent1 }, line: { type: "none" }, objectName: `nx${i}` });
  s.addText(k, tb({ x: 5.85, y: y + 0.45, w: 0.6, h: 0.6, fontSize: 18, bold: true, color: HEX.lt1, align: "center", valign: "middle" }));
  s.addText(h, tb({ x: 6.7, y: y + 0.15, w: 5.8, h: 0.45, fontSize: 18, bold: true, color: C.text1 }));
  s.addText(b, tb({ x: 6.7, y: y + 0.6, w: 5.8, h: 0.8, fontSize: 14, color: C.text2, valign: "top" }));
});
s.addNotes("Cải tiến đã làm: ghép hai model bằng trung bình xác suất. Ở 1 seed (TB fold 0,622), bản ghép hơn ExHuBERT +0,032 nhưng so với model đơn tốt hơn (wav2vec2-vi) chỉ +0,014, KTC chứa 0. Sau ngày nộp, nhóm chạy lại 3 seed với gộp frame đã sửa, số epoch cố định và quy tắc kết luận viết trước khi chạy: bản ghép đạt 0,606 ± 0,008 UA gộp và hơn wav2vec2-vi ở mọi seed (trung bình +0,014). Nhưng ghép 2 seed của chính wav2vec2-vi đã tăng +0,009 so với một lần chạy. So thẳng hai bản ghép cùng cỡ (5 seed, hậu kiểm), bản ghép ExHuBERT + vi chỉ hơn bản ghép 2 seed vi +0,004 [−0,004; +0,021], KTC chứa 0. Vậy phần lớn mức tăng có thể chỉ do lấy trung bình hai model; phần do khác encoder nhỏ và chưa phân biệt được với 0. Phép so với \"lần chạy tốt hơn\" (+0,000) bị lệch vì lần tốt hơn chỉ là lần may mắn hơn. Ghép hai seed của cùng wav2vec2-en cũng tăng (+0,015 / +0,006 / +0,014). Oracle (accuracy 0,711) chỉ đo mức khác nhau giữa hai model, không chứng minh hai model bổ sung cho nhau: cặp với wav2vec2-en cũng có 0,706.");

// 12b. Calibration (report 4.6; code/results/report_calibration_v1.md) ------------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phần 4: Phân tích sâu" });
s.addText("Cải tiến đo được: hiệu chỉnh độ tin cậy", { placeholder: "title" });
box(s, M, 1.55, 4.6, 5.0, HEX.dk1);
s.addText("0,178 → 0,090", tb({ x: M + 0.4, y: 1.9, w: 3.9, h: 1.0, fontSize: 40, bold: true, color: HEX.lt1 }));
s.addText("ECE của ExHuBERT sau hiệu chỉnh nhiệt độ", tb({ x: M + 0.4, y: 2.9, w: 3.9, h: 0.6, fontSize: 16, color: HEX.lt2, valign: "top" }));
s.addText("Sai với độ tin cậy > 0,8: 14,6% → 6,1% số câu", tb({ x: M + 0.4, y: 3.65, w: 3.9, h: 0.8, fontSize: 16, bold: true, color: HEX.accent2 }));
s.addText("UA không đổi (argmax giữ nguyên). T của mỗi fold chọn trên 4 fold còn lại, tức là trên người nói khác.",
  tb({ x: M + 0.4, y: 4.6, w: 3.9, h: 1.5, fontSize: 14, color: HEX.lt2, valign: "top" }));
const calRows = [
  [{ text: "Hệ thống (1 seed)", options: hdr }, { text: "T", options: { ...hdr, align: "center" } },
    { text: "ECE trước → sau", options: { ...hdr, align: "center" } }, { text: "Sai, tin cậy > 0,8", options: { ...hdr, align: "center" } }],
  [cell("ExHuBERT", { bold: true, color: HEX.accent1 }), cell("1,51–2,46", { align: "center" }), cell("0,178 → 0,090", { align: "center", bold: true, color: HEX.accent1 }), cell("14,6% → 6,1%", { align: "center", bold: true, color: HEX.accent1 })],
  [cell("wav2vec2-vi"), cell("1,59–1,68", { align: "center" }), cell("0,139 → 0,021", { align: "center" }), cell("10,3% → 2,0%", { align: "center" })],
  [cell("wav2vec2-en"), cell("2,27–2,65", { align: "center" }), cell("0,243 → 0,023", { align: "center" }), cell("19,5% → 1,5%", { align: "center" })],
  [cell("Bản ghép ExHuBERT + vi"), cell("1,23–1,52", { align: "center" }), cell("0,089 → 0,033", { align: "center" }), cell("7,0% → 3,0%", { align: "center" })],
];
s.addTable(calRows, { x: 5.6, y: 1.55, w: 7.1, colW: [2.5, 1.3, 1.8, 1.5], rowH: 0.48, border: { type: "solid", color: "DDE2EA", pt: 0.75 },
  fill: { color: "FFFFFF" }, fontFace: "Arial", objectName: "tbl_calib" });
box(s, 5.6, 4.25, 7.1, 2.3, HEX.lt2);
s.addText([
  { text: "Bản ghép không còn ECE thấp nhất", options: { bold: true, breakLine: true } },
  { text: "Sau hiệu chỉnh, wav2vec2-vi (0,021) thấp hơn bản ghép (0,033): ECE thấp của bản ghép trước đó chủ yếu do lấy trung bình.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Thử với model v2 của app (304 câu, 2 người nói)", options: { bold: true, breakLine: true } },
  { text: "T = 2,23: sai mà rất chắc chắn 9,5% → 0%. Kiểm tra sơ bộ; app chưa áp dụng." },
], tb({ x: 5.85, y: 4.4, w: 6.6, h: 2.05, fontSize: 14, color: C.text1, valign: "top" }));
s.addNotes("Đây là cải tiến đo được của Phần 4. Về UA, nhóm chưa có cải tiến nào được chứng minh: cao độ khoảng 0, ghép model chưa tách được khỏi tác dụng lấy trung bình. Nhưng lỗi khiến app không dùng ExHuBERT làm mặc định là sai mà rất chắc chắn, và hiệu chỉnh nhiệt độ giảm đúng lỗi đó. Cách làm: chia log-xác suất cho T rồi softmax lại; T của fold k chọn bằng NLL nhỏ nhất trên 4 fold còn lại, nên không nhìn tập test. ExHuBERT vẫn lệch nhất sau hiệu chỉnh vì T dao động rộng giữa các fold. Giới hạn: 1 seed, một T cho mọi lớp, chưa thử trên ghi âm thật. Nguồn: script 51, report_calibration_v1.md.");

// 13. Conclusion -------------------------------------------------------------
pres.addSection({ title: "Kết luận" });
s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Kết luận" });
s.addText("Kết luận và hướng phát triển", { placeholder: "title" });
s.addText([
  { text: "Với người nói mới, bản ghép đạt 0,606 ± 0,008 UA gộp (3 seed), wav2vec2-vi đơn 0,592; chia theo câu, ExHuBERT đạt 0,694", options: { bullet: true, breakLine: true } },
  { text: "Ghép ExHuBERT + wav2vec2-vi hơn model đơn ở mọi seed, nhưng không hơn rõ bản ghép 2 seed wav2vec2-vi (+0,004, KTC chứa 0); cao độ chưa giúp", options: { bullet: true, breakLine: true } },
  { text: "Cải tiến đo được: hiệu chỉnh nhiệt độ giảm ECE của ExHuBERT 0,178 → 0,090, UA không đổi", options: { bullet: true, breakLine: true } },
  { text: "Giới hạn: 1 seed không đủ cho hiệu ứng 1–2 điểm (đã chạy lại 3 seed); speaker 0 chiếm 42%", options: { bullet: true, breakLine: true } },
  { text: "Tiếp theo: kiểm chứng trên bộ dữ liệu khác (tiếng Thái), encoder tiếng Việt lớn hơn, app nhiều người nói bằng FastDiar", options: { bullet: true } },
], { placeholder: "body", paraSpaceAfter: 6, fontSize: 18 });
s.addNotes("Tóm lại ba ý: con số thật khi gặp người nói mới, điều gì giúp và điều gì không, và giới hạn còn lại. Ghép hai model hơn model đơn ở mọi seed, nhưng chưa tách được phần do hai encoder khác nhau với phần do lấy trung bình hai model. wav2vec2-vi ngang ExHuBERT ở 1 seed; ở 5 seed dương ở mọi seed nhưng KTC chứa 0 ở 4 seed và hai bên train khác số epoch, nên chỉ nói được là không kém. Sửa phần đệm: ExHuBERT có xu hướng tăng, wav2vec2-vi đổi dấu theo seed; các cách ghép phức tạp hơn không hơn trung bình xác suất. Mời thầy và các bạn đặt câu hỏi.");

pres.writeFile({ fileName: OUT }).then(async () => {
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
});
