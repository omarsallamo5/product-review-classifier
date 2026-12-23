# -*- coding: utf-8 -*-
"""Arabic models guide: what each classifier does, how it scored, and why.

Every number is read from reports/tuning.json and reports/final_model.json, so
the document cannot drift from the runs.

    python -m src.report_ar_models  ->  Explainer/Models-Guide-Arabic.pdf
"""
from __future__ import annotations

import html

from src import config, models
from src.utils import get_logger, load_json

log = get_logger("report_ar_models")

REQUIRED = ["SVM", "Logistic Regression", "Naive Bayes", "Decision Tree"]
BONUS = ["ID3", "Random Forest", "ExtraTrees", "Gradient Boosting",
         "HistGradientBoosting", "LightGBM", "K-Nearest Neighbours", "Neural Network"]

AR_NAME = {
    "SVM": "آلة المتجهات الداعمة (SVM)",
    "Logistic Regression": "الانحدار اللوجستي (Logistic Regression)",
    "Naive Bayes": "مصنّف بايز الساذج (Naive Bayes)",
    "Decision Tree": "شجرة القرار (CART)",
    "ID3": "شجرة ID3 (بالإنتروبي)",
    "Random Forest": "الغابة العشوائية (Random Forest)",
    "ExtraTrees": "الأشجار الإضافية (Extra Trees)",
    "Gradient Boosting": "التعزيز التدريجي الكلاسيكي (Gradient Boosting)",
    "HistGradientBoosting": "التعزيز بالهيستوجرام (HistGradientBoosting)",
    "LightGBM": "لايت جي بي إم (LightGBM)",
    "K-Nearest Neighbours": "أقرب الجيران (KNN)",
    "Neural Network": "الشبكة العصبية (MLP)",
}

# (كيف يعمل، ما يجيده، أين يفشل) — النصوص وصفية، والأرقام كلها من التقارير.
AR_DESC = {
    "SVM": (
        "يبحث عن الحد الفاصل اللي بيسيب أكبر هامش بين الكلاسات. في النص بنستخدم النسخة الخطية "
        "(<span class='en'>LinearSVC</span>) لأن الفضاء عالي الأبعاد (TF-IDF) بيتفصل خطياً أصلاً.",
        "أقوى موديل في المقارنة على النص: بيمسك الكلمات والعبارات اللي بتفرّق بين الكلاسات بكفاءة، "
        "والتنبؤ بيه سريع جداً.",
        "مش بيطلّع احتمالات (<span class='en'>predict_proba</span>)، فلو عايز تعرض ثقة للمستخدم "
        "لازم تعايره على بيانات إضافية، وده بيكلّف دقة. وكمان حساس لقيمة <span class='en'>C</span> "
        "ولازم عدد تكرارات أكبر عشان يتقارب على هذا الفضاء."),
    "Logistic Regression": (
        "موديل خطي بيحوّل مجموع أوزان الكلمات لاحتمال لكل كلاس بـ<span class='en'>softmax</span>. "
        "كل كلمة لها وزن، والوزن ده هو اللي بيتعلمه.",
        "سريع، مستقر، ومعاملاته مفهومة: تقدر تطلع أقوى الكلمات لكل كلاس. أداؤه قريب جداً من "
        "<span class='en'>SVM</span> مع إنه أبسط، وبيطلّع احتمالات أصلية.",
        "الحدود اللي بيرسمها خطية، فمش بيمسك التفاعلات المعقدة بين الكلمات من غير ما تضيفها بنفسك "
        "كـ<span class='en'>n-grams</span>."),
    "Naive Bayes": (
        "بيحسب لكل كلاس احتمالاً من حاصل ضرب احتمالات الكلمات، بافتراض إن الكلمات مستقلة عن بعضها. "
        "بنستخدم النسخة <span class='en'>Multinomial</span> لأنها المناسبة لعدّ الكلمات وTF-IDF "
        "غير السالب.",
        "أسرع موديل في المشروع كله، وبيطلع نتيجة معقولة بجهد قليل، وده بيخليه أساس مقارنة ممتاز. "
        "مع الـ<span class='en'>oversampling</span> اتقدم بشكل واضح.",
        "افتراض استقلال الكلمات غلط في اللغة: «not good» مش كلمتين مستقلتين. وده اللي بيفسّر إن "
        "دقته الكلية معقولة لكن <span class='en'>macro-F1</span> أقل من الخطيين."),
    "Decision Tree": (
        "بيقسم البيانات على أسئلة متتالية (<span class='en'>feature &lt;= value</span>) وكل سؤال "
        "بيقلل عدم النقاء (<span class='en'>Gini</span>)، لحد ما يوصل لأوراق فيها الكلاس.",
        "أسهل موديل في الشرح، ومفيد كمرجع: لو شجرة بسيطة أداؤها قريب من موديل معقد، يبقى الإشارة "
        "مش معقدة.",
        "على النص بيفشل نسبياً: بعد <span class='en'>SVD</span> الأعمدة بقت أرقام مضغوطة مش كلمات، "
        "فالتقسيمات مش قابلة للتفسير، والشجرة بتحفظ ضوضاء التدريب بدل ما تتعلم الإشارة."),
    "ID3": (
        "نفس فكرة الشجرة لكن بمعيار الإنتروبي (كسب المعلومات) بدل <span class='en'>Gini</span>. "
        "لازم تتقال الحقيقة: <span class='en'>sklearn</span> مش بتنفّذ <span class='en'>ID3</span> "
        "الأصلي (اللي بيشتغل على صفات فئوية ومن غير تقليم)، فاللي عندنا شجرة إنتروبي على أعمدة "
        "رقمية، يعني أقرب لـ<span class='en'>C4.5</span>.",
        "بيوضح الفرق بين مقياسي التقسيم، والأرقام بتقرب جداً من <span class='en'>CART</span>، وده "
        "استنتاج مفيد: المقياس مش هو الفرق الكبير هنا.",
        "نفس مشاكل الشجرة على النص، وزيادة: الإنتروبي بيميل لتقسيمات بأفرع كتير على الأعمدة المضغوطة."),
    "Random Forest": (
        "غابة من أشجار قرار، كل شجرة بتتدرب على عينة عشوائية من الصفوف والأعمدة، والقرار النهائي "
        "بالتصويت أو متوسط الاحتمالات.",
        "بيقلل مشكلة الشجرة الواحدة في الحفظ الزائد، وثابت أكتر على بيانات مختلفة.",
        "على النص المضغوط بـ<span class='en'>SVD</span> بيدفع تمن التعميم: كل شجرة بتشوف أعمدة "
        "قليلة، والإشارة النصية متوزعة على كتير منها، فأداؤه أقل من الخطي بواضح."),
    "ExtraTrees": (
        "زي الغابة العشوائية لكن بيختار نقاط القطع عشوائياً بدل البحث عن الأفضل، فالتنويع أكبر "
        "والتدريب أسرع.",
        "أسرع من الغابة العشوائية وبيقلل التباين أكتر.",
        "التعميم الزيادة بيقلل الدقة على إشارة نصية ضعيفة أصلاً في كل عمود مضغوط."),
    "Gradient Boosting": (
        "أشجار بتتدرب بالتوالي، كل شجرة جديدة بتصحح أخطاء اللي قبلها بالاعتماد على التدرّج.",
        "قوي جداً على البيانات الجدولية الكثيفة، وده السبب في وجوده في المقارنة.",
        "على النص المضغوط بـ<span class='en'>SVD</span> بيكلّف وقت طويل مقابل نتيجة أقل من الخطي، "
        "وده درس في اختيار الموديل المناسب لنوع الإشارة."),
    "HistGradientBoosting": (
        "نسخة حديثة من التعزيز التدريجي بتقسّم قيم الأعمدة لهيستوجرام، فبتدرب أسرع وبذاكرة أقل.",
        "أسرع بكتير من الكلاسيكي ونتيجته أفضل منه هنا، وده يوضح فايدة تحسين التنفيذ.",
        "لسه محدود بقدرة الأشجار على تمثيل إشارة نصية عالية الأبعاد."),
    "LightGBM": (
        "تعزيز تدريجي بينمو الشجرة بالعرض (<span class='en'>leaf-wise</span>) بدل المستوى، "
        "فبيوصل لنفس العمق بعدد أوراق أقل.",
        "أفضل موديل من عائلة الأشجار في هذه المقارنة، وطبيعي لأنه الأحدث والأكفأ في التنفيذ.",
        "بيحتاج بيانات كفاية لكل ورقة، وده أقل مشكلة هنا، لكنه لسه أقل من الخطي على TF-IDF."),
    "K-Nearest Neighbours": (
        "بيحفظ كل صفوف التدريب، وعند التنبؤ بيدور على أقرب <span class='en'>k</span> جيران "
        "وبياخد أغلبية كلاساتهم، مع ترجيح بالمسافة.",
        "مفيد كمرجع لأن مفيش فيه تدريب فعلي: أي نتيجة ضعيفة بتبقى بسبب الفضاء نفسه مش بسبب تدريب.",
        "على نص مضغوط بـ<span class='en'>SVD</span> بيعاني: المسافات في الأبعاد العالية بتتقارب، "
        "والتنبؤ غالي. وجرّبنا عليه <span class='en'>oversampling</span> فنزل أكتر، لأن الصفوف "
        "المكررة بقت تسيطر على كل حي."),
    "Neural Network": (
        "شبكة بطبقة مخفية، بتتعلم تمثيلاً غير خطي للفيتشرز المضغوطة، وبتطلع احتمال لكل كلاس.",
        "قادرة على تمثيل تفاعلات غير خطية، وبالـ<span class='en'>oversampling</span> بقت أفضل من "
        "قبل بواضح.",
        "على 100 بُعد مضغوط مش عندها ما يكفي من الإشارة عشان تتفوق على الخطي، ووقت تدريبها أطول "
        "وحساسة للإعدادات."),
}


def esc(x) -> str:
    return html.escape(str(x))


CSS = """
@page { size: A4; margin: 17mm 15mm 18mm 15mm;
        @bottom-center { content: counter(page) " / " counter(pages); font-family: "DejaVu Sans", sans-serif; font-size: 9pt; color:#64748b; }
        @top-center { content: "دليل الموديلات — Product Review Classifier — Machine Learning"; font-family: "Noto Naskh Arabic", "DejaVu Sans", sans-serif; font-size: 8pt; color:#94a3b8; } }
@page :first { @top-center { content: ""; } @bottom-center { content: ""; } }
* { box-sizing: border-box; }
body { font-family: "Noto Naskh Arabic", "Noto Sans Arabic", sans-serif; direction: rtl; text-align: right;
       font-size: 10.4pt; line-height: 1.85; color: #1f2937; }
h1 { font-size: 18pt; color: #1e3a8a; margin: 0 0 4px; }
h2 { font-size: 13pt; color: #1e3a8a; margin: 16px 0 6px; padding-bottom: 3px; border-bottom: 2px solid #dbeafe; }
h3 { font-size: 11.5pt; color: #1e40af; margin: 12px 0 3px; }
p { margin: 5px 0; }
ul { margin: 4px 0; padding-right: 18px; }
li { margin: 2px 0; }
.en { direction: ltr; unicode-bidi: isolate; font-family: "DejaVu Sans", sans-serif; font-size: 9.4pt; }
.num { direction: ltr; unicode-bidi: isolate; font-family: "DejaVu Sans", sans-serif; }
table { width: 100%; border-collapse: collapse; margin: 8px 0; font-size: 8.8pt; }
th { background: #1e3a8a; color: white; padding: 5px 6px; font-weight: 600; }
td { padding: 4px 6px; border-bottom: 1px solid #e2e8f0; }
tr:nth-child(even) td { background: #f8fafc; }
.req { color: #166534; font-weight: 700; }
.bonus { color: #92400e; font-weight: 700; }
.card { border: 1px solid #dbeafe; border-radius: 8px; padding: 8px 12px; margin: 8px 0 12px; background: #f8fafc; }
.card .kv { font-size: 9.4pt; color: #334155; }
.callout { background: #eff6ff; border-right: 4px solid #3b82f6; padding: 9px 13px; margin: 10px 0; border-radius: 6px; }
.warn { background: #fff7ed; border-right: 4px solid #f97316; padding: 9px 13px; margin: 10px 0; border-radius: 6px; }
.cover { text-align: center; padding-top: 40mm; }
.cover h1 { font-size: 24pt; }
.cover .sub { color: #475569; font-size: 11.5pt; margin-bottom: 26px; }
.cover .box { display: inline-block; text-align: right; border: 1px solid #cbd5e1; border-radius: 10px;
              padding: 12px 20px; color: #334155; font-size: 10pt; }
.small { font-size: 9pt; color: #64748b; }
.tag { font-size: 8.5pt; padding: 1px 7px; border-radius: 999px; }
.tag-req { background: #dcfce7; color: #166534; }
.tag-bonus { background: #fef3c7; color: #92400e; }
"""


def build_html() -> str:
    tuning = {t["model"]: t for t in load_json(config.REPORTS / "tuning.json")}
    final = load_json(config.REPORTS / "final_model.json")
    clean = load_json(config.CLEANING_REPORT)["target"]
    sample = load_json(config.REPORTS / "sample_stats.json")

    order = REQUIRED + BONUS
    missing = [m for m in order if m not in tuning]
    if missing:
        raise SystemExit(f"no tuning record for: {missing}")

    winner = final["model"]
    best_by_val = final["selection"]["best_by_metric"]
    best_val = final["selection"]["best_by_metric_val_f1"]
    win_val = final["validation"]["f1_macro"]
    test_rows = final["test_rows"]
    train_rows = final["training_rows"]
    search_rows = tuning[order[0]].get("search_rows", config.N_TUNE_SEARCH)

    # ---------- per-model sections ----------
    sections = []
    for idx, name in enumerate(order, start=1):
        t = tuning[name]
        how, good, bad = AR_DESC[name]
        required = name in REQUIRED
        tag = ('<span class="tag tag-req">مطلوب</span>' if required
               else '<span class="tag tag-bonus">إضافي (bonus)</span>')
        params = "، ".join(
            f"<span class='en'>{esc(k.split('__')[-1])}</span> = <span class='num'>{esc(v)}</span>"
            for k, v in t["best_params"].items()) or "الإعدادات الافتراضية"
        sub = idx if required else idx - len(REQUIRED)
        section_no = 2 if required else 3
        sections.append(f"""
<h3>{section_no}.{sub} {esc(AR_NAME[name])} {tag}</h3>
<p><b>كيف يعمل:</b> {how}</p>
<p><b>ما يجيده:</b> {good}</p>
<p><b>أين يفشل على نص زي هذا:</b> {bad}</p>
<div class="card">
  <div class="kv"><b>أفضل إعدادات من البحث:</b> {params}</div>
  <div class="kv"><b>النتائج:</b> <span class="en">macro-F1</span> على الـ<span class="en">validation</span>
  = <span class="num">{t['val_f1_macro']:.4f}</span>، وعلى الاختبار =
  <span class="num">{t['test']['f1_macro']:.4f}</span>، والدقة =
  <span class="num">{t['test']['accuracy']:.4f}</span>، وقيمة <span class="en">ROC-AUC</span> =
  <span class="num">{t['test']['roc_auc_ovr_macro']:.4f}</span></div>
  <div class="kv"><b>التكلفة:</b> <span class="num">{t['n_combinations']}</span> تركيبة × 3 folds =
  <span class="num">{t['n_fits']}</span> عملية تدريب، زمن البحث
  <span class="num">{t['tuning_seconds']:.0f}</span> ثانية، وإعادة التدريب على كل بيانات التدريب
  <span class="num">{t['refit_seconds']:.0f}</span> ثانية.</div>
</div>""")

    # ---------- comparison table ----------
    def row(name):
        t = tuning[name]
        cls = "req" if name in REQUIRED else "bonus"
        label = "مطلوب" if name in REQUIRED else "إضافي"
        return (f"<tr><td class='{cls}'>{label}</td><td>{esc(AR_NAME[name])}</td>"
                f"<td class='num'>{t['val_f1_macro']:.4f}</td>"
                f"<td class='num'>{t['test']['f1_macro']:.4f}</td>"
                f"<td class='num'>{t['test']['accuracy']:.4f}</td>"
                f"<td class='num'>{t['tuning_seconds']:.0f}</td></tr>")

    table_rows = "\n".join(row(n) for n in sorted(order, key=lambda n: -tuning[n]["val_f1_macro"]))

    # ---------- what the numbers say ----------
    nb = tuning["Naive Bayes"]["val_f1_macro"]
    knn = tuning["K-Nearest Neighbours"]["val_f1_macro"]
    lin_best = max(tuning["SVM"]["val_f1_macro"], tuning["Logistic Regression"]["val_f1_macro"])
    tree_best = max(tuning[n]["val_f1_macro"] for n in
                    ("Decision Tree", "ID3", "Random Forest", "ExtraTrees",
                     "Gradient Boosting", "HistGradientBoosting", "LightGBM"))
    mlp = tuning["Neural Network"]["val_f1_macro"]

    return f"""<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8">
<style>{CSS}</style></head><body>

<div class="cover">
  <div class="sub">Helwan National University — Faculty of Computers and Information Technology<br/>
  Machine Learning — Fall 2026</div>
  <h1>دليل الموديلات</h1>
  <div class="sub">Models Guide — Product Review Classifier</div>
  <div class="box">
    <div>الداتاست: <span class="num">{clean['rows_after_cleaning']:,}</span> مراجعة بعد التنضيف</div>
    <div>الموديلات: <span class="num">12</span> (أربعة مطلوبة + ثمانية إضافية)</div>
    <div>عينة البحث: <span class="num">{search_rows:,}</span> مراجعة، <span class="num">3</span> folds</div>
    <div>الميتريك الأساسي: <span class="en">macro-F1</span></div>
    <div>الفايز على مجموعة التحقق: <span class="en">{esc(best_by_val)}</span>
      (<span class="num">{best_val:.4f}</span>)</div>
    <div>الموديل المنشور: <span class="en">{esc(winner)}</span></div>
  </div>
  <p class="small" style="margin-top:22px">كل رقم في الملف ده مقروء من
  <span class="en">reports/tuning.json</span> و <span class="en">reports/final_model.json</span>،
  مش مكتوب بخط اليد.</p>
</div>

<h2>١. المقدمة</h2>
<p>المشكلة: تصنيف نص مراجعة منتج إلى ثلاثة كلاسات — إيجابي، محايد، سلبي — على داتاست
<span class="en">Amazon Fine Food Reviews</span>. بعد التنضيف فضل <span class="num">{clean['rows_after_cleaning']:,}</span>
مراجعة، توزيعها <span class="num">{clean['class_share_pct']['Positive']}%</span> إيجابي و
<span class="num">{clean['class_share_pct']['Negative']}%</span> سلبي و
<span class="num">{clean['class_share_pct']['Neutral']}%</span> محايد، فالمشكلة غير متوازنة والقياس
المناسب هو <span class="en">macro-F1</span> مش الدقة وحدها. التقسيم
<span class="num">70/15/15</span> للتدريب والتحقق والاختبار، والاختبار
<span class="num">{test_rows:,}</span> مراجعة لم يُستخدم في الاختيار.</p>
<p>كل موديل اتدرب على نفس البيانات، واتيونينج بـ<span class="en">GridSearchCV</span> على عينة
<span class="num">{search_rows:,}</span> مراجعة من التدريب بـ<span class="num">3</span> folds،
والميتريك هو <span class="en">macro-F1</span>. بعد البحث، أفضل إعدادات بتتعاد تدريبها على كل بيانات
التدريب (<span class="num">{train_rows:,}</span> مراجعة) وتتقاس على التحقق والاختبار. كل الأرقام
في هذا الدليل من التشغيل الحقيقي.</p>

<h2>٢. الموديلات الأربعة المطلوبة</h2>
<p>الكورس بيطلب أربعة موديلات تحديداً: <span class="en">SVM</span>،
<span class="en">Logistic Regression</span>، <span class="en">Naive Bayes</span>،
<span class="en">Decision Trees</span>. الأربعة موجودين تحت بالتفصيل، وكل واحد بشرح ونتائجه.</p>
{''.join(sections[:4])}

<h2>٣. الموديلات الإضافية (bonus)</h2>
<p>الثمانية دول زيادة عن المطلوب، وموجودين عشان المقارنة تكون كاملة: شجرة <span class="en">ID3</span>
بالإنتروبي، غابة عشوائية، أشجار إضافية، تعزيز تدريجي كلاسيكي وبالهيستوجرام،
<span class="en">LightGBM</span>، أقرب الجيران، وشبكة عصبية.</p>
{''.join(sections[4:])}

<h2>٤. جدول المقارنة الكامل</h2>
<table>
<tr><th>الحالة</th><th>الموديل</th><th>Val macro-F1</th><th>Test macro-F1</th><th>Accuracy</th><th>زمن البحث (ث)</th></tr>
{table_rows}
</table>
<p class="small">الترتيب تنازلي بـ<span class="en">validation macro-F1</span>. الاختبار مش مستخدم
في الترتيب ولا في الاختيار.</p>

<h2>٥. الحكم النهائي</h2>
<p><b>الفايز على الـ<span class="en">validation</span>:</b>
<span class="en">{esc(best_by_val)}</span> بـ<span class="num">{best_val:.4f}</span>
<span class="en">macro-F1</span>، وهو أعلى من كل الموديلات التانية.</p>
<p><b>المنشور فعلاً:</b> <span class="en">{esc(winner)}</span> بـ
<span class="num">{win_val:.4f}</span> على الـ<span class="en">validation</span>. السبب إن الواجهة
(<span class="en">GUI</span>) بتعرض درجة ثقة، والـ<span class="en">SVM</span> الخطي مش بيطلّع
احتمالات أصلية (<span class="en">predict_proba</span>)، فهو مش صالح للنشر من غير معايرة.
الفرق بين الاتنين <span class="num">{abs(best_val - win_val):.4f}</span> لصالح
<span class="en">{esc(best_by_val)}</span>.</p>
<div class="warn"><b>المقايضة بصراحة:</b> لو المطلوب أعلى دقة تصنيف بس، الـ<span class="en">SVM</span>
هو الاختيار. لكن المطلوب موديل بيشرح نفسه للمستخدم بثقة، فده بيستبعد الـ<span class="en">SVM</span>
من غير معايرة. <b>ملاحظة:</b> بديل الـ<span class="en">SVM</span> المعاير (calibrated) اتحسب في
تشغيل سابق لكنه <b>لم يُعَد قياسه في هذا التشغيل</b>، فمش منشور رقمه هنا؛ ذكره في التقرير كخيار
للتجربة القادمة.</div>

<h2>٦. إيه اللي الأرقام بتقوله</h2>
<ul>
<li><b>الخطي بيكسب على النص:</b> أفضل موديل خطي (<span class="num">{lin_best:.4f}</span>) أعلى من
أفضل موديل من عائلة الأشجار (<span class="num">{tree_best:.4f}</span>). السبب إن TF-IDF بيدي إشارة
موزعة على آلاف الأعمدة، والموديل الخطي بيوزن كل عمود لوحده بكفاءة، بينما الأشجار بتشتغل على أعمدة
مضغوطة بـ<span class="en">SVD</span> وبتفقد التفاصيل وبتقسّم على قيم مش قابلة للتفسير.</li>
<li><b>Naive Bayes اتحسن بالـ<span class="en">oversampling</span>:</b> وصل
<span class="num">{nb:.4f}</span> بعد ما كان أضعف بكتير، لأن تكرار الكلاسات القليلة بيدّي الموديل
فرصة يشوفها بدل ما يغلّب الإيجابي.</li>
<li><b>KNN اتحسن؟ لأ، نزل:</b> <span class="num">{knn:.4f}</span> بعد التجربة. السبب إن الصفوف
المكررة بقت هي الأقرب لكل نقطة، فالقرار بيتشوّه. الدرس: نفس العلاج مبيشتغلش مع كل موديل، والقياس
هو اللي بيقول.</li>
<li><b>الشبكة العصبية في النص المضغوط:</b> <span class="num">{mlp:.4f}</span> — أقل من الخطي،
لأن 100 بُعد مضغوط مش كفاية عشان الشبكة تبني تمثيلاً أفضل من وزن مباشر على TF-IDF.</li>
<li><b>الدرس العام:</b> الفرق الحقيقي مش في «أقوى موديل»، لكن في <b>تمثيل البيانات</b>. نفس الموديل
الخطي على TF-IDF بيهزم نماذج أحدث على أعمدة مضغوطة، وده اللي المفروض تقوله في المناقشة.</li>
</ul>

<p class="small">كل الأرقام: <span class="en">reports/tuning.json</span> (لكل موديل: أفضل إعدادات،
نتيجة CV، نتيجة التحقق والاختبار، زمن البحث وإعادة التدريب)، و
<span class="en">reports/tuning_summary.json</span> (حجم عينة البحث وعدد التركيبات)، و
<span class="en">reports/final_model.json</span> (اختيار الموديل المنشور ونتائجه).</p>

</body></html>"""


def main() -> None:
    from weasyprint import HTML

    html_text = build_html()
    out = config.ROOT / "Explainer"
    out.mkdir(exist_ok=True)
    (out / "models_guide.html").write_text(html_text, encoding="utf-8")
    pdf = out / "Models-Guide-Arabic.pdf"
    HTML(string=html_text, base_url=str(config.ROOT)).write_pdf(str(pdf))
    log.info("wrote %s", pdf)


if __name__ == "__main__":
    main()
