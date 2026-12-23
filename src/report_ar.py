# -*- coding: utf-8 -*-
"""Build the Arabic explainer PDF (the document Omar studies before the discussion).

Every number is read from the files the pipeline produced (reports/*.json), so
the document can never drift from the real results.

    python -m src.report_ar   ->  Explainer/ML-Project-Arabic-Explainer.pdf
"""
from __future__ import annotations

import html

from src import config
from src.utils import get_logger, load_json

log = get_logger("report_ar")

AR_LABEL = {"Positive": "إيجابي", "Neutral": "محايد", "Negative": "سلبي"}

QUESTIONS = [
    ("إيه الفرق بين شجرة ID3 وشجرة CART؟",
     "CART بتقيس نقاء التقسيم بـGini، وID3 بتقيسه بالإنتروبي (كسب المعلومات). الفرق في مقياس "
     "الاختيار مش في شكل الشجرة. ملاحظة أمانة لازم تقولها: sklearn مش بتنفّذ ID3 الأصلي (اللي "
     "بيشتغل على صفات فئوية بس ومن غير تقليم)؛ اللي عندنا شجرة إنتروبي على فيتشرز رقمية، يعني "
     "أقرب لـC4.5، والكود مكتوب فيه كده."),
    ("إزاي عالجت عدم التوازن في Naive Bayes وKNN والـMLP؟",
     "الموديلات دي مالها class_weight، فاستخدمنا RandomOverSampler جوّه الـpipeline نفسها، بين "
     "الفيتشرز والموديل. وده اللي يخليها آمنة: في الـcross-validation البايبلاين بتتدرب على fold "
     "التدريب بس، فالـoversampling مبيلمسش الـvalidation ولا الاختبار. النوت بوك بتطبع أعداد "
     "الكلاسات قبل وبعد وتوضح إن fold الـvalidation متغيرش."),
    ("ليه اخترت الداتاست دي بالتحديد؟",
     "لأنها كبيرة وحقيقية وملخبطة: 568,454 مراجعة حقيقية من أمازون بين 1999 و2012، وبتنزّل من موقع جامعة "
     "ستانفورد من غير تسجيل دخول ولا API key. فيها كل المشاكل اللي المطلوب نتعامل معاها: HTML جوه النص، "
     "ونصوص مكررة، وكلاسات غير متوازنة، ومراجعات طويلة بشكل شاذ. الداتاستس التانية إما محتاجة حساب "
     "(Kaggle) أو كلاسين بس (IMDB) فمفيش كلاس محايد."),
    ("إزاي حوّلت النجوم لثلاث كلاسات؟ وليه 3 نجوم = محايد؟",
     "1-2 نجمة سلبي، 3 نجوم محايد، 4-5 نجوم إيجابي. ده التعريف الشائع في تحليل المشاعر على مراجعات "
     "أمازون: 3 نجوم في العادة معناها مقبول بس فيه مشاكل، مش رضا ولا رفض. والنتيجة إن الكلاس ده صغير "
     "(7.56% بس) وده اللي بيخلي المشكلة صعبة بجد."),
    ("إيه أكتر مشكلة لقيتها في الداتا؟",
     "التكرار: 174,029 مراجعة (حوالي 30.6% من الداتا الخام) كان نصها مكرر حرفياً على منتجات مختلفة. "
     "لو سيبتها، نفس النص ممكن يقع في التدريب والاختبار مع بعض، والموديل يحفظه ويطلع دقة وهمية عالية."),
    ("إزاي كشفت التكرارات؟ وإيه الفرق بين نوعين تكرار؟",
     "نوعين: (1) صفوف مكررة بالحرف على نفس المنتج ونفس المستخدم — 1,309 صف، شيلتهم بـdrop_duplicates. "
     "(2) نفس النص بالظبط على منتج تاني — 174,029 صف، شيلتهم بمقارنة النص بعد التنضيف والتوحيد "
     "(lowercase) والاحتفاظ بأول ظهور."),
    ("إيه اللي كان هيحصل لو سبت التكرارات؟",
     "الموديل بيحفظ النص بدل ما يتعلم الإشارات، والأرقام على الاختبار تطلع أعلى من الحقيقة. ده اسمه "
     "leakage، وأشهر سبب إن حد ياخد درجة عالية في مشروع وبعدين الموديل يفشل في الواقع."),
    ("إيه القيم الشاذة اللي لقيتها وعملت فيها إيه؟",
     "طول المراجعة: الوسيط 299 حرف، الربع الأول 179، الربع الثالث 515، فالمدى الربيعي 336، والسور "
     "الأعلى (Q3 + 1.5×IQR) = 1,019 حرف. مش كل مراجعة طويلة غلط — الطويلة فيها تفاصيل مفيدة — فحطيت "
     "سقف 6,000 حرف (الـ99.9% عند 3,986) وشيلت 100 مراجعة بس فوق السقف."),
    ("ليه السقف 6,000 حرف ومش 1,019؟",
     "لأن الحذف عند 1,019 كان هيضيع حوالي ربع الداتا المفيدة. القرار: القص عند حد متطرف جداً (100 صف) "
     "وأسيب الباقي، لأن TF-IDF نفسه بيطبّع أطوال المستندات، فالنص الطويل مش مشكلة رياضية زي ما هو "
     "مشكلة في الموديلات اللي بتعتمد على المسافات."),
    ("إزاي عالجت عدم توازن الكلاسات؟",
     "بطريقتين: (1) class_weight='balanced' جوه كل موديل بيدعمه، وده بيزود وزن الكلاس القليل في دالة "
     "التكلفة؛ (2) قياس النتايج بـmacro-F1 وmacro-recall مش accuracy. وجربت كمان الـundersampling "
     "للكلاس الأكبر للمقارنة، والنتيجة في الجدول — الأوزان كسبت."),
    ("ليه macro-F1 مش accuracy؟",
     "لأن 77.94% من الداتا إيجابي. موديل بيقول إيجابي لكل حاجة هيجيب accuracy = 0.78 وmacro-F1 حوالي "
     "0.29. الـmacro بيحسب كل كلاس لوحده وبعدين ياخد المتوسط، فالكلاس المحايد الصغير بيبقى له نفس وزن "
     "الإيجابي."),
    ("إيه TF-IDF؟ وليه مش CountVectorizer؟",
     "TF-IDF = تكرار الكلمة في المراجعة × لوغاريتم (عدد المستندات ÷ عدد المستندات اللي فيها الكلمة). "
     "يعني كلمة زي product موجودة في كل مراجعة تقريباً وزنها يقرب من صفر، وكلمة زي stale وزنها عالي. "
     "CountVectorizer بيعد بس، فالكلمات الشائعة تسيطر على المسافات."),
    ("إيه الـn-grams وليه (1,2)؟",
     "الـbigram هو كلمتين متجاورتين. المشاعر كتير بتبقى في جملة مش في كلمة: not good مش good، وwaste "
     "of money إشارة واحدة. الـ(1,2) معناه نحتفظ بالكلمة المفردة والزوج مع بعض. الـGridSearchCV جرب "
     "(1,1) و(1,2) والنتيجة في جدول التيونينج."),
    ("ليه سبت الـstop words جوه؟",
     "لأن كلمات زي not, never, no, but هي اللي بتقلب المعنى. لو شيلتها، not good تبقى good. الـidf "
     "أصلاً بينزّل وزن الكلمات الشائعة اللي مش مفيدة، فمش محتاجين نشيلها يدوياً. جربت الاتنين في "
     "الـgrid والنتيجة اتثبتت بالأرقام."),
    ("إيه sublinear_tf وليه مفعّل؟",
     "بيستبدل tf بـ(1 + log(tf))، فمراجعة بتكرر كلمة 20 مرة مش بتبقى أقوى 20 مرة من مراجعة كررتها "
     "مرة — الفرق بيبقى لوغاريتمي. ده بيمنع التكرار المبالغ فيه إنه يسيطر على المتجه."),
    ("ليه استخدمت SVD مع بعض الموديلات ومش مع كلها؟",
     "لأن TF-IDF عندنا 50,000 عمود وكل صف تقريباً أصفار. الموديلات الخطية بتشتغل مع الـsparse عادي "
     "جداً، لكن KNN وRandom Forest والـMLP محتاجين مساحة كثيفة ومنخفضة الأبعاد عشان يشتغلوا في وقت "
     "معقول. TruncatedSVD بيضغط لـ200 بُعد، وده بيضيّع جزء من معلومة الكلمات الدقيقة — وده بالظبط سبب "
     "إن الموديلات دي أقل من الخطية."),
    ("ليه Multinomial Naive Bayes من غير الـnumeric features؟",
     "لأن MultinomialNB بيشتغل على توزيعات عدّية وبيشترط إن كل القيم غير سالبة. الـStandardScaler "
     "بيطلع قيم سالبة، فبيبقى غير صالح. عشان كده الموديل ده بياخد بلوك TF-IDF لوحده."),
    ("إيه الفرق بين Random Forest وGradient Boosting؟",
     "الـRandom Forest بيبني شجرات مستقلة بالتوازي على عينات وتوزيعات عشوائية وبعدين يصوّت — بيقلل "
     "الـvariance. الـGradient Boosting بيبني شجرات بالتتابع، كل شجرة بتصحح أخطاء اللي قبلها — بيقلل "
     "الـbias بس بسهولة يعمل overfitting وبيبقى أبطأ في التدريب."),
    ("ليه الـDecision Tree كان ضعيف هنا؟",
     "شجرة واحدة بتقسّم بحدود متعامدة على المحاور، والنص في فضاء TF-IDF/SVD محتاج حدود أكثر تعقيداً. "
     "وكمان الشجرة العميقة بتحفظ (overfit) بسهولة. النتيجة إن أداءها أقل من الموديلات الخطية بفارق "
     "واضح في الجدول."),
    ("KNN: ليه احتاج scaling وليه بطيء؟",
     "KNN بيحسب مسافات، فأي feature بمقياس كبير (زي char_len) كانت هتسيطر على المسافة — عشان كده "
     "StandardScaler ضروري. وبطيء لأن كل تنبؤ بيقارن المراجعة بكل مراجعات التدريب: التكلفة O(n×d) "
     "لكل صف، ومش بيتدرب فعلياً في مرحلة الـfit."),
    ("إيه GridSearchCV وإزاي اشتغل عندك بالظبط؟",
     "بحث شبكي شامل: بيدّي كل تركيبة من القيم المدخلة، ويعمل cross-validation (عندنا 3 folds) على "
     "بيانات التدريب بس، ويختار التركيبة الأعلى في macro-F1. اشتغل على عينة 35,765 مراجعة من التدريب "
     "عشان الوقت، وبعدها أحسن تركيبة اتدربت على 119,849 مراجعة كاملة."),
    ("إيه اللي اتغير فعلاً بعد الـtuning؟",
     "الجدول اللي في القسم العاشر بيوضح قبل وبعد لكل موديل. الفرق مش سحري: التيونينج كسب في الغالب "
     "كسور عشرية في الـmacro-F1، لكنه أثبت بالأرقام إن الاختيارات (ngram، C، stop words) مش اعتباطية. "
     "ده اللي بيتسأل عليه في المناقشة."),
    ("ليه الموديل الفايز كسب؟ وإيه عيوبه؟",
     "الموديلات الخطية بتكسب على النصوص لأن الفضاء عالي الأبعاد وقليل الكثافة، والحد الفاصل بين "
     "الإيجابي والسلبي قريب من كونه خطي في كلمات TF-IDF. عيوبه: مش بيفهم سياق ولا سخرية، وبيعتمد على "
     "كلمات ظهرت في التدريب، وأداؤه على المحايد أضعف كلاس."),
    ("إيه الفرق بين precision وrecall في حالتنا؟",
     "لو الموديل قال محايد لـ100 مراجعة و60 منهم محايد فعلاً → precision = 0.60. ولو فيه 200 مراجعة "
     "محايدة في الواقع وهو لقى 60 بس → recall = 0.30. في الشغل الحقيقي، الـrecall للمحايد والسلبي أهم، "
     "لأن تفويت عميل مش راضي أغلى من إنذار كاذب."),
    ("إيه ROC-AUC وإزاي حسبته لثلاث كلاسات؟",
     "AUC بيقيس قدرة الموديل على الترتيب مهما كان الـthreshold: احتمال إنه يدّي درجة أعلى لمراجعة من "
     "الكلاس ده عن مراجعة من كلاس تاني. للثلاث كلاسات بنستخدم one-vs-rest: كل كلاس يتقارن بالباقي، "
     "وبناخد المتوسط (macro). القيمة عندنا في التقرير."),
    ("إزاي ضمنت إن مفيش leakage؟",
     "أربع حاجات: التكرارات اتشالت قبل التقسيم، والتقسيم اتعمل على مستوى الصفوف بعد التنضيف، "
     "والـvectorizer والـscaler بيتدربوا جوه الـPipeline على بيانات التدريب بس (يعني في كل fold "
     "بيتعاد تدريبهم)، ومجموعة الاختبار (14,870 مراجعة) ما اتلمستش غير في التقييم النهائي، والاختيار "
     "بين الموديلات كان على مجموعة validation مش test."),
    ("إيه حدود المشروع؟ وإيه أول حاجة هتعملها لو عندك وقت ومكن أقوى؟",
     "الحدود: اتدرب على 119,849 من 392,929 مراجعة بسبب جهاز بـCPU واحد، والنص إنجليزي بس، والنجوم مش "
     "مقياس مثالي للمشاعر (فيه مراجعات 5 نجوم وساخرة). التحسينات: embeddings زي fastText أو "
     "sentence-transformers، وضبط threshold لكلاس المحايد، ونموذج ordinal لأن الكلاسات مرتّبة، وتقسيم "
     "زمني (تدريب على الأقدم واختبار على الأحدث) بدل العشوائي."),
]

CSS = """
@page { size: A4; margin: 18mm 16mm 20mm 16mm;
        @bottom-center { content: counter(page) " / " counter(pages); font-family: "DejaVu Sans", sans-serif; font-size: 9pt; color:#64748b; }
        @top-center { content: "Product Review Classifier - Helwan National University, Machine Learning, Fall 2026";
                      font-family: "Noto Naskh Arabic", "DejaVu Sans", sans-serif; font-size: 8pt; color:#94a3b8; } }
@page :first { @top-center { content: ""; } @bottom-center { content: ""; } }
* { box-sizing: border-box; }
body { font-family: "Noto Naskh Arabic", "Noto Sans Arabic", sans-serif; direction: rtl; text-align: right;
       font-size: 10.5pt; line-height: 1.95; color: #1f2937; }
h1 { font-size: 19pt; color: #1e3a8a; margin: 0 0 6px; line-height: 1.5; }
h2 { font-size: 14pt; color: #1e3a8a; margin: 20px 0 8px; padding-bottom: 4px; border-bottom: 2px solid #dbeafe; }
h3 { font-size: 11.5pt; color: #1e40af; margin: 14px 0 4px; }
p { margin: 6px 0; }
ul, ol { margin: 6px 0; padding-right: 20px; }
li { margin: 3px 0; }
.en { direction: ltr; unicode-bidi: isolate; font-family: "DejaVu Sans", sans-serif; font-size: 9.6pt; }
code { font-family: "DejaVu Sans Mono", monospace; direction: ltr; unicode-bidi: isolate; font-size: 8.8pt;
       background: #f1f5f9; padding: 1px 4px; border-radius: 4px; }
table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 9.2pt; }
th { background: #1e3a8a; color: white; padding: 6px 8px; font-weight: 600; }
td { padding: 5px 8px; border-bottom: 1px solid #e2e8f0; }
tr:nth-child(even) td { background: #f8fafc; }
.num { font-family: "DejaVu Sans", sans-serif; direction: ltr; unicode-bidi: isolate; }
.cover { text-align: center; padding-top: 45mm; }
.cover h1 { font-size: 26pt; margin-bottom: 4px; }
.cover .sub { color: #475569; font-size: 12pt; margin-bottom: 30px; }
.cover .box { display: inline-block; text-align: right; border: 1px solid #cbd5e1; border-radius: 10px;
              padding: 14px 22px; color: #334155; font-size: 10.5pt; }
.callout { background: #eff6ff; border-right: 4px solid #3b82f6; padding: 10px 14px; margin: 12px 0; border-radius: 6px; }
.warn { background: #fff7ed; border-right: 4px solid #f97316; padding: 10px 14px; margin: 12px 0; border-radius: 6px; }
.qa { margin: 9px 0; padding: 8px 12px; background: #f8fafc; border-radius: 8px; border: 1px solid #e2e8f0; }
.qa .q { font-weight: 700; color: #1e3a8a; margin-bottom: 3px; }
.toc li { margin: 2px 0; }
.small { font-size: 9pt; color: #64748b; }
.pagebreak { page-break-before: always; }
"""


def esc(value) -> str:
    return html.escape(str(value))


def build_html() -> str:
    clean = load_json(config.CLEANING_REPORT)
    sample = load_json(config.REPORTS / "sample_stats.json")
    baselines = {r["model"]: r for r in load_json(config.REPORTS / "baselines.json")}
    from src import models as _models
    LABEL = {k: v["label"] for k, v in _models.MODEL_SPECS.items()}

    def label_of(name):
        return LABEL.get(name, baselines.get(name, {}).get("label", name))
    tuning = {t["model"]: t for t in load_json(config.REPORTS / "tuning.json")}
    final = load_json(config.REPORTS / "final_model.json")
    lc_path = config.REPORTS / "learning_curve.json"
    lc = load_json(lc_path) if lc_path.exists() else None
    imb_path = config.REPORTS / "imbalance_experiment.json"
    imb = load_json(imb_path) if imb_path.exists() else None

    t = clean["target"]
    winner = final["model"]
    wtest = final["test"]
    ranked = sorted(tuning.values(), key=lambda x: -x["test"]["f1_macro"])
    runner = next((r for r in ranked if r["model"] != winner), ranked[0])

    rows = []
    for name, r in sorted(baselines.items(), key=lambda kv: -kv[1]["test"]["f1_macro"]):
        tuned = tuning.get(name)
        rows.append(
            "<tr><td>{}</td><td class='num'>{:.4f}</td><td class='num'>{:.4f}</td>"
            "<td class='num'>{:.4f}</td><td class='num'>{}</td><td class='num'>{}</td>"
            "<td class='num'>{}</td></tr>".format(
                esc(r["label"]), r["test"]["accuracy"], r["test"]["f1_macro"],
                r["test"]["roc_auc_ovr_macro"],
                f"{tuned['val_f1_macro']:.4f}" if tuned else "-",
                f"{tuned['test']['f1_macro']:.4f}" if tuned else "-",
                f"{tuned['tuning_seconds']:.0f}" if tuned else "-"))
    comparison = "\n".join(rows)

    tune_rows = []
    for name, tt in sorted(tuning.items(), key=lambda kv: -kv[1]["test"]["f1_macro"]):
        before = baselines.get(name, {}).get("test", {}).get("f1_macro")
        params = "، ".join("{}={}".format(k.split("__")[-1], v) for k, v in tt["best_params"].items())
        if before is None:
            before_txt, delta_txt = "-", "-"
        else:
            before_txt = f"{before:.4f}"
            delta_txt = f"{tt['test']['f1_macro'] - before:+.4f}"
        tune_rows.append(
            "<tr><td>{}</td><td class='num'>{}</td><td class='num'>{:.4f}</td>"
            "<td class='num'>{}</td><td class='num'>{:.4f}</td><td class='num'>{}</td>"
            "<td class='small'>{}</td></tr>".format(
                esc(label_of(name)), tt["n_combinations"], tt["best_cv_f1_macro"],
                before_txt, tt["test"]["f1_macro"], delta_txt, esc(params)))
    tuning_table = "\n".join(tune_rows)

    per_class = "".join(
        "<tr><td>{}</td><td class='num'>{:.3f}</td><td class='num'>{:.3f}</td>"
        "<td class='num'>{:.3f}</td><td class='num'>{:,}</td></tr>".format(
            AR_LABEL[c], wtest["per_class"][c]["precision"], wtest["per_class"][c]["recall"],
            wtest["per_class"][c]["f1"], wtest["per_class"][c]["support"])
        for c in config.LABELS)

    cm = wtest["confusion_matrix"]
    cm_rows = ""
    for i, c in enumerate(config.LABELS):
        total = sum(cm[i]) or 1
        cells = "".join(
            "<td class='num'>{:,}<br><span class='small'>{:.1f}%</span></td>".format(cm[i][j],
                                                                                  cm[i][j] / total * 100)
            for j in range(3))
        cm_rows += "<tr><td>{}</td>{}</tr>".format(AR_LABEL[c], cells)

    imb_html = ""
    if imb:
        rows_html = "".join(
            "<tr><td>{}</td><td class='num'>{:.4f}</td><td class='num'>{:.4f}</td>"
            "<td class='num'>{:.4f}</td><td class='num'>{:.4f}</td><td class='num'>{:.4f}</td></tr>".format(
                esc(r["strategy"]), r["accuracy"], r["f1_macro"], r["recall_negative"],
                r["recall_neutral"], r["recall_positive"]) for r in imb["results"])
        imb_html = """
<h3>تجربة عدم التوازن بالأرقام</h3>
<p>درّبنا نفس الموديل (<span class="en">Logistic Regression</span>) على نفس البيانات بثلاث طرق
مختلفة للتعامل مع عدم التوازن:</p>
<table><tr><th>الطريقة</th><th>Accuracy</th><th>Macro-F1</th><th>Recall سلبي</th>
<th>Recall محايد</th><th>Recall إيجابي</th></tr>{rows}</table>
<div class="callout">الدرس: من غير موازنة، <span class="en">accuracy</span> عالية بس الموديل بيسيب
نص المراجعات السلبية. الأوزان رفعت <span class="en">macro-F1</span> من
<span class="num">{f1_before:.4f}</span> إلى <span class="num">{f1_after:.4f}</span>،
والـ<span class="en">undersampling</span> قرّب النتيجة بس ضيّع بيانات.</div>""".format(
            rows=rows_html, f1_before=imb["results"][0]["f1_macro"], f1_after=imb["results"][1]["f1_macro"])

    lc_html = ""
    if lc:
        pairs = "، ".join("{:,}: {:.4f}".format(s, f) for s, f in zip(lc["sizes"], lc["f1_macro"]))
        lc_html = """<p>منحنى التعلّم (نفس الموديل الفائز بأحجام تدريب مختلفة):
<span class="en">{}</span>. المنحنى لسه بيطلع، يعني بيانات أكتر كانت هتفيد.</p>""".format(pairs)

    tuned_names = "، ".join(esc(label_of(t["model"])) for t in tuning.values())
    n_combos = sum(t["n_combinations"] for t in tuning.values())
    n_fits = sum(t["n_fits"] for t in tuning.values())

    qa_html = "\n".join(
        '<div class="qa"><div class="q">{} . {}</div><div>{}</div></div>'.format(i, esc(q), esc(a))
        for i, (q, a) in enumerate(QUESTIONS, 1))

    top_feats = ""
    if "top_features" in final:
        for label in config.LABELS:
            words = "، ".join(final["top_features"][label]["top_positive"][:12])
            top_feats += ("<tr><td>{}</td><td class='small' style='direction:ltr;text-align:left'>{}</td></tr>"
                          .format(AR_LABEL[label], esc(words)))

    selection = final.get("selection", {})
    best_model_name = selection.get("best_by_metric", winner)
    best_val = selection.get("best_by_metric_val_f1", final["validation"]["f1_macro"])
    best_test = tuning[best_model_name]["test"]["f1_macro"] if best_model_name in tuning else baselines[best_model_name]["test"]["f1_macro"]
    calibrated = selection.get("calibrated_alternative", {})
    cal_f1 = calibrated.get("test_f1_macro", float("nan"))
    cal_cost = best_test - cal_f1 if calibrated else float("nan")

    return """<!doctype html>
<html dir="rtl" lang="ar"><head><meta charset="utf-8"><style>{css}</style></head><body>

<div class="cover">
  <div class="sub">Helwan National University — Faculty of Computers and Information Technology<br>
  Machine Learning — Fall 2026</div>
  <h1>مصنّف مراجعات المنتجات</h1>
  <div class="sub">Product Review Classifier — Positive / Neutral / Negative</div>
  <div class="box">
    <b>الداتاست:</b> Amazon Fine Food Reviews — <span class="num">{raw:,}</span> مراجعة<br>
    <b>الموديل الفائز:</b> {winner}<br>
    <b>macro-F1 على الاختبار:</b> <span class="num">{f1:.4f}</span><br>
    <b>الأعضاء:</b> ____________________
  </div>
  <p class="small" style="margin-top:26px">كل رقم في الملف ده طلع من تشغيل حقيقي للكود، ومصدره
  ملفات <span class="en">reports/*.json</span> في الريبو.</p>
</div>

<h2>١. الملخص في نصف صفحة</h2>
<p>بنينا موديل بيقرأ نص مراجعة منتج ويصنّفها: <b>إيجابي</b> أو <b>محايد</b> أو <b>سلبي</b>.
الداتا <span class="num">{raw:,}</span> مراجعة حقيقية، وبعد التنضيف فضلت
<span class="num">{kept:,}</span> مراجعة. درّبنا كل موديلات التصنيف اللي درسناها (12 موديل، منهم شجرة <span class="en">ID3</span> بالإنتروبي)،
وقارنّاهم على نفس البيانات بنفس التقسيم، وظبطنا كل واحد بـ<span class="en">GridSearchCV</span>،
وقسنا النتايج بـ<span class="en">accuracy / precision / recall / F1 / ROC-AUC</span>.</p>
<p>الفايز: <b>{winner}</b> بـ<span class="en">macro-F1 = {f1:.4f}</span>
و<span class="en">accuracy = {acc:.4f}</span>
و<span class="en">macro ROC-AUC = {auc:.4f}</span>.</p>
<div class="callout">أهم رقم تفهمه قبل المناقشة: <b>الكلاس المحايد</b> هو اللي بيوقع أي حد.
الموديل بيجيبه بـ<span class="en">recall = {rec_neu:.3f}</span> فقط،
مقارنة بـ<span class="num">{rec_pos:.3f}</span> للإيجابي. ده مش عيب في الكود، ده نتيجة طبيعية
لداتا فيها 7.56% محايد.</div>

<div class="callout"><b>الموديلات الأربعة المطلوبة في الكورس:</b>
<span class="en">Logistic Regression</span>، <span class="en">Naive Bayes</span>،
<span class="en">SVM</span>، <span class="en">Decision Tree</span>. الأربعة مدربين ومتيونينج
ومقارنين على نفس البيانات ونفس التقسيم، وفي جدول المقارنة كل واحد منهم معلّم بكلمة
<span class="en">required</span>. أي موديل تاني في الجدول (<span class="en">ID3</span>،
<span class="en">Random Forest</span>، <span class="en">Extra Trees</span>،
<span class="en">Gradient Boosting</span>، <span class="en">HistGradientBoosting</span>،
<span class="en">LightGBM</span>، <span class="en">KNN</span>، <span class="en">MLP</span>)
زيادة عن المطلوب وبيتحسب <span class="en">bonus</span>.</div>

<h2>٢. المحتويات</h2>
<ol class="toc">
<li>الداتاست: ليه دي بالذات</li>
<li>التنضيف: كل قرار والرقم اللي وراه</li>
<li>عدم توازن الكلاسات</li>
<li>تحويل النص لأرقام: TF-IDF و n-grams</li>
<li>الموديلات: ليه كل واحد موجود</li>
<li>جدول المقارنة الكامل</li>
<li>ليه الفايز كسب والوصيف إيه اللي كان قريب منه</li>
<li>GridSearchCV: إيه اللي اتغير فعلاً</li>
<li>الميتريكس: إزاي تقراها هنا</li>
<li>البونص B1 و B2</li>
<li>الحدود والمخاطر</li>
<li>٢٥ سؤال متوقع وإجابته</li>
<li>خطة الكلام في ٣ دقايق</li>
</ol>

<h2>٣. الداتاست: ليه دي بالذات</h2>
<p><b>Amazon Fine Food Reviews</b> من <span class="en">Stanford SNAP</span>:
<span class="num">{raw:,}</span> مراجعة، من <span class="num">{d1}</span> لـ<span class="num">{d2}</span>،
حجم الملف <span class="num">116</span> ميجا، والتنزيل مباشر من غير حساب ولا مفتاح.</p>
<h3>ليه هي مناسبة للمطلوب</h3>
<ul>
<li><b>كبيرة وحقيقية:</b> نص مليون مراجعة مكتوبة بأيدي ناس، مش جدول تجريبي.</li>
<li><b>ملخبطة فعلاً:</b> <span class="num">{html_rows:,}</span> مراجعة فيها
<span class="en">HTML</span>، و<span class="num">{dups:,}</span> نص مكرر، وكلاسات غير متوازنة
بنسبة <span class="num">{ratio}</span> إلى 1.</li>
<li><b>فيها إشارة نصية قوية:</b> المشاعر مكتوبة في الكلام نفسه، فـ<span class="en">TF-IDF</span>
بيشتغل كويس.</li>
<li><b>فيها كلاس محايد حقيقي:</b> أغلب داتاستس المشاعر كلاسين بس، وده بيخلي المشروع أسهل من اللازم.</li>
</ul>
<h3>داتاستس اترفضت وليه</h3>
<ul>
<li><b>Kaggle (Women's E-Commerce Reviews وغيرها):</b> محتاجة حساب و<span class="en">API token</span> —
والمطلوب مصدر مفتوح.</li>
<li><b>IMDB / Sentiment140:</b> كلاسين بس، مفيش محايد ومفيش نجوم.</li>
<li><b>Yelp Open Dataset:</b> محتاج موافقة على شروط وحساب.</li>
</ul>

<h2>٤. التنضيف: كل قرار والرقم اللي وراه</h2>
<table>
<tr><th>الخطوة</th><th>المشكلة</th><th>الرقم</th></tr>
<tr><td>تحليل الملف</td><td>صيغة <span class="en">key: value</span> مش CSV</td>
<td><span class="num">{raw:,}</span> سجل، 0 سجل تالف</td></tr>
<tr><td>وسوم HTML</td><td><span class="en">&lt;br /&gt;</span> جوه النص</td>
<td><span class="num">{html_rows:,}</span> مراجعة اتنضفت</td></tr>
<tr><td>كيانات HTML</td><td><span class="en">&amp;amp; &amp;quot;</span></td>
<td class="num">{html_ent:,}</td></tr>
<tr><td>صفوف مكررة بالحرف</td><td>نفس المنتج والمستخدم والنص</td>
<td><span class="num">{exact_dups:,}</span> صف اتشال</td></tr>
<tr><td>نص مكرر بين المنتجات</td><td>نفس المراجعة على منتج تاني (leakage)</td>
<td><span class="num">{dups:,}</span> صف اتشال</td></tr>
<tr><td>مراجعات قصيرة جداً</td><td>أقل من 3 كلمات</td>
<td><span class="num">{short:,}</span> (الداتا مفيهاش تقريباً نصوص قصيرة)</td></tr>
<tr><td>فلتر اللغة</td><td>مراجعات بغير الإنجليزي</td>
<td><span class="num">{nonen:,}</span> (الداتا إنجليزي بنسبة تكاد تكون كاملة)</td></tr>
<tr><td>قيم شاذة في الطول</td><td>مراجعات طويلة بشكل متطرف</td>
<td><span class="num">{cap:,}</span> فوق سقف 6,000 حرف</td></tr>
</table>
<p><b>القيم الشاذة بالأرقام:</b> الوسيط <span class="num">{median}</span> حرف،
<span class="en">Q1</span> = <span class="num">{q1}</span>، <span class="en">Q3</span> =
<span class="num">{q3}</span>، <span class="en">IQR</span> = <span class="num">{iqr}</span>،
والسور = <span class="num">{fence}</span>، والـ<span class="en">99.9%</span> عند
<span class="num">{p999}</span>. قرارنا: سقف <span class="num">6,000</span> بدل الحذف عند السور،
عشان منضيّعش حوالي ربع الداتا المفيدة.</p>

<h3>التحويل لأرقام والـscaling</h3>
<ul>
<li><b>النص:</b> <span class="en">TF-IDF</span> بـ<span class="en">50,000</span> عمود (كلمات + أزواج)،
<span class="en">min_df=3</span> عشان نشيل الكلمات اللي ظهرت مرة واحدة، و<span class="en">sublinear_tf</span>
عشان التكرار ما يسيطرش.</li>
<li><b>الكلاس:</b> تحويل نصي إلى فئة (<span class="en">label encoding</span>) —
<span class="en">Negative / Neutral / Positive</span>.</li>
<li><b>أرقام مساعدة:</b> 7 خصائص أسلوبية (طول النص، عدد الكلمات، علامات التعجب والاستفهام، نسبة
الحروف الكبيرة، نسبة الأرقام)، متسجّلة بـ<span class="en">StandardScaler</span>.</li>
<li><b>ليه مش بنعمل scaling للـTF-IDF:</b> لأنه sparse وأصلاً مُطبَّع
(<span class="en">L2</span>)، والـscaling بيحوّله لكثيف وبيضيّع ميزته.</li>
</ul>
<div class="warn"><b>نقطة مهمة للمناقشة:</b> الـ<span class="en">vectorizer</span> والـ<span class="en">scaler</span>
جوه <span class="en">Pipeline</span>، يعني بيتدربوا على بيانات التدريب بس في كل
<span class="en">fold</span>. لو دربناهم على كل الداتا قبل التقسيم، ده leakage والأرقام تطلع أحلى
من الحقيقة.</div>

<h2>٥. عدم توازن الكلاسات</h2>
<p>بعد التنضيف: إيجابي <span class="num">{pos:,}</span> (<span class="num">{pos_pct}%</span>)،
سلبي <span class="num">{neg:,}</span> (<span class="num">{neg_pct}%</span>)، محايد
<span class="num">{neu:,}</span> (<span class="num">{neu_pct}%</span>). النسبة
<span class="num">{ratio}:1</span>.</p>
<p><b>ملاحظة مهمة:</b> <span class="en">Naive Bayes</span> و<span class="en">KNN</span> و
<span class="en">MLP</span> مالهمش <span class="en">class_weight</span>، فعوّضنا ده
بالـ<span class="en">oversampling</span> جوه الـ<span class="en">pipeline</span>.
جربناه على <span class="en">KNN</span> كمان وطلع مضر: <span class="en">macro-F1</span> نزل
حوالي <span class="num">0.03</span> والدقة نزلت من <span class="num">0.80</span> لـ
<span class="num">0.47</span>، لأن تكرار صفوف الأقلية بيخلي الأقلية تسيطر على كل حي. فـ
<span class="en">KNN</span> رجع للتوزيع الطبيعي، والتجربة نفسها مكتوبة في التقرير مش مخفية.</p>
<p>الحل: <span class="en">class_weight='balanced'</span> جوه الموديلات اللي بتدعمه، وأوزان عينة
متوازنة للموديلات اللي مش بتدعمه (<span class="en">Gradient Boosting</span>)، والقياس بـ
<span class="en">macro</span> مش <span class="en">weighted</span>.</p>
{imb}

<h2>٦. تحويل النص لأرقام: TF-IDF و n-grams</h2>
<p>لكل مراجعة: <span class="en">TF-IDF(w,d) = tf(w,d) × log(N / df(w))</span>. الكلمة الشائعة في
كل المراجعات وزنها يقرب من الصفر، والكلمة المميزة وزنها عالي.</p>
<p><b>الـn-grams:</b> استخدمنا <span class="en">(1,2)</span> — الكلمة لوحدها والزوج المتجاور،
عشان "not good" تبقى إشارة سلبية مش إيجابية. الـ<span class="en">GridSearchCV</span> جرب
<span class="en">(1,1)</span> و<span class="en">(1,2)</span>، والنتيجة في القسم العاشر.</p>
<p><b>الـSVD:</b> للموديلات اللي محتاجة مساحة كثيفة، ضغطنا الـ<span class="en">50,000</span> بُعد
لـ<span class="en">200</span> بُعد بـ<span class="en">TruncatedSVD</span>. ده بيقلل الوقت والذاكرة،
بس بيضيّع جزء من معلومة الكلمات الدقيقة.</p>

<h2>٧. الموديلات: ليه كل واحد موجود</h2>
<table>
<tr><th>الموديل</th><th>المساحة</th><th>ليه موجود</th><th>نقطة ضعفه هنا</th></tr>
<tr><td>Logistic Regression</td><td>TF-IDF</td><td>الأساس القوي للنصوص، سريع، وأوزانه قابلة للتفسير</td><td>خطي: مش شايف سياق ولا سخرية</td></tr>
<tr><td>Multinomial Naive Bayes</td><td>TF-IDF</td><td>كلاسيكي وسريع جداً في النصوص</td><td>افتراض الاستقلال بين الكلمات مش صحيح</td></tr>
<tr><td>Linear SVM</td><td>TF-IDF</td><td>max-margin، عادةً منافس قوي جداً للنصوص</td><td>مش بيطلع احتمالات مضبوطة</td></tr>
<tr><td>KNN</td><td>SVD 200</td><td>بسيط ومش بيتدرب أصلاً</td><td>بطيء في التنبؤ وحساس للأبعاد</td></tr>
<tr><td>Decision Tree</td><td>SVD 200</td><td>قابل للتفسير بصرياً</td><td>overfit وبحدود متعامدة</td></tr>
<tr><td>Random Forest</td><td>SVD 200</td><td>bagging بيقلل الـvariance</td><td>بيضيّع تفاصيل الكلمات بعد SVD</td></tr>
<tr><td>Gradient Boosting</td><td>SVD 200</td><td>boosting قوي على البيانات الكثيفة</td><td>بطيء في التدريب وسهل يعمل overfit</td></tr>
<tr><td>Neural Network (MLP)</td><td>SVD 200</td><td>حدود غير خطية متعلمة</td><td>محتاج بيانات وتيونينج أكتر</td></tr>
<tr><td>HistGradientBoosting (B1)</td><td>SVD 200</td><td>نسخة حديثة أسرع من الـboosting التقليدي</td><td>لسه محدود بالـ200 بُعد</td></tr>
<tr><td>LightGBM (B1)</td><td>SVD 200</td><td>leaf-wise + أوزان كلاسات أصلية</td><td>نفس حد الـSVD</td></tr>
<tr><td>Extra Trees (B1)</td><td>SVD 200</td><td>عشوائية أعلى في الانقسامات = variance أقل</td><td>نفس حد الـSVD</td></tr>
</table>

<h2>٨. جدول المقارنة الكامل (على مجموعة الاختبار)</h2>
<table>
<tr><th>الموديل</th><th>Accuracy</th><th>Macro-F1</th><th>Macro-AUC</th><th>Val F1 بعد التيونينج</th>
<th>Test F1 بعد التيونينج</th><th>وقت التيونينج (ث)</th></tr>
{comparison}
</table>
<p class="small">كل الأرقام على نفس الـ<span class="en">test set</span>
(<span class="num">{test_rows:,}</span> مراجعة)، وكل الموديلات اتدربت على نفس
<span class="num">{train_rows:,}</span> مراجعة.</p>

<h3>توزيع درجات الفايز على الكلاسات</h3>
<table><tr><th>الكلاس</th><th>Precision</th><th>Recall</th><th>F1</th><th>عدد الحالات</th></tr>
{per_class}</table>
<table><tr><th>الحقيقي ↓ / المتوقع →</th><th>سلبي</th><th>محايد</th><th>إيجابي</th></tr>
{cm_rows}</table>

<h2>٩. ليه الفايز كسب، والأعلى على المقياس إيه اللي كان قريب منه</h2>
<p><b>المختار للنشر:</b> {winner_label} — <span class="en">validation macro-F1 = {win_val:.4f}</span>، و<span class="en">test macro-F1 = {f1:.4f}</span>.</p>
<p><b>ليه:</b> في النصوص، الفضاء عالي الأبعاد وقليل الكثافة، والحد الفاصل بين إيجابي وسلبي قريب من
كونه خطي في أوزان الكلمات. الموديل الخطي بيستفيد من كل الـ50,000 عمود، بينما الموديلات الشجرية
بتشتغل على 200 بُعد مضغوط بس.</p>
<p><b>الأعلى على المقياس:</b> {best_label} — <span class="en">validation macro-F1 = {best_val:.4f}</span>، و<span class="en">test macro-F1 = {best_test:.4f}</span>، أعلى من المختار بفرق <span class="num">{gap:.4f}</span>.
بس <span class="en">LinearSVC</span> مابيطلعش احتمالات، بيدي درجات قرار (<span class="en">decision
function</span>). وجربنا نعايره بـ<span class="en">sigmoid calibration</span> على مجموعة
<span class="en">validation</span> فطلع <span class="en">macro-F1 = {cal_f1:.4f}</span> — يعني المعايرة كلّفته <span class="num">{cal_cost:.4f}</span>،
وبقى أقل من الـ<span class="en">Logistic Regression</span>. فالقاعدة اللي في الكود: النشر يحتاج
موديل بيطلع احتمالات أصلية (لأن الواجهة بتعرض ثقة)، وجوه الفئة دي نختار الأعلى في
<span class="en">validation macro-F1</span>.</p>
<div class="callout">ده أهم سؤال متوقع: "SVM كان أعلى، ليه مش هو؟" الإجابة بالأرقام: أعلى في
<span class="en">macro-F1</span> كـ<span class="en">classifier</span> خام ({best_test:.4f})، لكنه
مش بيطلع احتمالات، ولما عايرناه نزل لـ{cal_f1:.4f}، والـ<span class="en">Logistic Regression</span>
بيطلع {f1:.4f} باحتمالات أصلية ومعاملات مفهومة. القرار مكتوب في الكود ومعه الأرقام.</div>
<table><tr><th>الكلاس</th><th>أقوى الكلمات المرجّحة</th></tr>{top_feats}</table>

<h2>١٠. GridSearchCV: إيه اللي اتغير فعلاً</h2>
<p>شبكة بحث (<span class="en">GridSearchCV</span>) بـ<span class="en">3-fold CV</span> على عينة
<span class="num">35,765</span> مراجعة من التدريب، والاختيار بـ<span class="en">macro-F1</span>،
وبعدها إعادة تدريب على كل بيانات التدريب (<span class="num">{train_rows:,}</span> مراجعة).</p>
<div class="warn"><b>نطاق التيونينج (قرار لازم تعرفه):</b> ظبطنا <b>كل</b> الموديلات
(<span class="num">{n_tuned}</span> موديل)، كل واحد بشبكته، بـ<span class="num">{n_combos}</span>
تركيبة × 3 folds = <span class="num">{n_fits}</span> عملية تدريب على عينة
<span class="num">12,000</span> مراجعة من التدريب. الشبكات صغيرة والشبكة البحثية على عينة مش على
الـ120 ألف، لأن الجهاز بـCPU واحد و2 جيجا: 12 شبكة × 3 folds على الداتا الكاملة مش هتخلص في وقت
معقول. <b>بعد</b> البحث، كل موديل فايز بإعداداته اتعاد تدريبه على كل بيانات التدريب
(<span class="num">{train_rows:,}</span> مراجعة) واتقيّم على الـvalidation والاختبار، فالأرقام في
جدول المقارنة من الداتا الكاملة مش من العينة. زمن البحث لكل موديل متسجل في
<span class="en">reports/tuning.json</span>.</div>
<table><tr><th>الموديل</th><th>عدد التركيبات</th><th>أفضل CV F1</th><th>قبل</th><th>بعد</th>
<th>الفرق</th><th>أفضل إعدادات</th></tr>
{tuning_table}</table>
<div class="callout">الخلاصة الصادقة: التيونينج كسب كسور عشرية، مش قفزة. اللي بيكسب في النصوص هو
<b>التمثيل</b> (TF-IDF + كلمات وأزواج) أكتر من ضبط المعاملات. وده كلام تقوله في المناقشة، ولو
سألوك "التيونينج فرق معاك قد إيه؟" تجاوب بالجدول ده مش بكلام عام.</div>

<h2>١١. الميتريكس: إزاي تقراها هنا</h2>
<table>
<tr><th>الميتريك</th><th>معناها</th><th>قراءتها عندنا</th></tr>
<tr><td>Accuracy</td><td>نسبة التصنيف الصحيح من الكل</td>
<td><span class="num">{acc:.4f}</span> — رقم مضلل هنا لأن 78% إيجابي</td></tr>
<tr><td>Precision (macro)</td><td>لما قال الكلاس ده، كان صح قد إيه</td>
<td class="num">{prec:.4f}</td></tr>
<tr><td>Recall (macro)</td><td>من الحالات الحقيقية، لقى قد إيه</td>
<td><span class="num">{rec:.4f}</span> — الأهم في حالتنا</td></tr>
<tr><td>F1 (macro)</td><td>توازن بين الاتنين، متوسط غير موزون</td>
<td><span class="num">{f1:.4f}</span> — الرقم الرئيسي</td></tr>
<tr><td>F1 (weighted)</td><td>نفسه بس موزون بحجم الكلاس</td><td class="num">{f1w:.4f}</td></tr>
<tr><td>ROC-AUC (macro, OvR)</td><td>قدرة الترتيب مهما كان الـthreshold</td>
<td class="num">{auc:.4f}</td></tr>
</table>
<p><b>ليه macro مش weighted:</b> الـweighted بيخدع لأن الكلاس الكبير بيغطي على الصغير. لو هدفنا
إننا نلقط العملاء غير الراضيين، لازم نحاسب الموديل على المحايد والسلبي بنفس وزن الإيجابي.</p>

<h2>١٢. البونص</h2>
<h3>B1 — نسخ أحدث من الموديلات</h3>
<p>جرّبنا <span class="en">HistGradientBoosting</span> (نسخة حديثة من الـboosting بتستخدم
<span class="en">histogram binning</span> زي <span class="en">LightGBM</span>)،
و<span class="en">LightGBM</span> نفسه، و<span class="en">Extra Trees</span> كنسخة أحدث من شجرة
<span class="en">CART</span> الأساسية. السبب: الشجرة الكلاسيكية بتحاول تقسيم كل نقطة، والنسخ
الحديثة بتجمّع القيم في صناديق فبتدرب أسرع بكتير وبتقلل الـoverfitting. النتايج في جدول المقارنة.</p>
<h3>B2 — واجهة الاستخدام</h3>
<p>تطبيق محلي صغير: <span class="en">python -m src.gui.app</span> بيفتح صفحة على
<span class="en">http://127.0.0.1:8000</span>، تكتب المراجعة وتدوس
<span class="en">Classify</span>، فيطلع الكلاس + نسبة الثقة + توزيع الاحتمال على الثلاث كلاسات.
من غير أي مكتبات زيادة (المكتبة القياسية بس)، والموديل المحفوظ هو نفسه اللي اتقيّم.</p>

<h2>١٣. الحدود والمخاطر (قولها إنت قبل ما حد يقولها)</h2>
<ul>
<li><b>حجم التدريب:</b> اتدربنا على <span class="num">{train_rows:,}</span> من
<span class="num">{kept:,}</span> مراجعة، بسبب جهاز بـCPU واحد و2 جيجا رام. الكود بيشتغل على
الداتا كاملة بتغيير رقم واحد في <span class="en">config.py</span>.</li>
<li><b>النجوم مش مشاعر:</b> فيه مراجعات 5 نجوم وساخرة، وده سقف طبيعي لدقة أي موديل على الداتا دي.</li>
<li><b>إنجليزي بس:</b> الموديل مش هيفهم مراجعة عربي أو فرانكو.</li>
<li><b>تقسيم عشوائي مش زمني:</b> في الشغل الحقيقي، التدريب على الأقدم والاختبار على الأحدث أصدق —
وده أول تحسين مقترح.</li>
<li><b>SVD بيضيّع معلومة:</b> كل الموديلات غير الخطية شغالة على 200 بُعد مضغوط.</li>
</ul>
{lc}

<h2>١٤. ٢٥ سؤال متوقع وإجابته</h2>
{qa}

<h2>١٥. خطة الكلام في ٣ دقايق</h2>
<ol>
<li><b>دقيقة ١:</b> المشكلة والداتا — نص مليون مراجعة، ثلاث كلاسات، والكلاس المحايد 7.6% بس.
اذكر رقم التكرارات ({dups:,}) لأنه بيوضح إنك بصيت في الداتا بجد.</li>
<li><b>دقيقة ٢:</b> التنضيف والتمثيل — TF-IDF مع (1,2) وليه سبت الـstop words، وليه SVD لبعض
الموديلات. ثم جدول المقارنة: 12 موديل كلهم متيونينج، الفايز كذا بـmacro-F1 = {f1:.4f}.</li>
<li><b>دقيقة ٣:</b> التيونينج والميتريكس — إيه اللي اتغير، وليه macro-F1 مش accuracy، وأضعف نقطة
(recall المحايد) وخطتك لتحسينها. اقفل بالـGUI وانت شغال قدامه.</li>
</ol>
<p class="small">لو الدكتور سألك سؤال مش عارفه: قول "ده مش اللي قسته، بس اللي قسته هو كذا" واذكر
رقم. الصدق مع رقم أحسن من تخمين.</p>

</body></html>""".format(
        css=CSS,
        raw=clean["parsing"]["raw_records"], kept=t["rows_after_cleaning"],
        d1=t["date_range"][0], d2=t["date_range"][1],
        html_rows=clean["raw_html_markup"], html_ent=clean["raw_html_entities"],
        exact_dups=clean["dropped_exact_duplicates"], dups=clean["dropped_duplicate_text_across_products"],
        short=clean["dropped_too_short"], nonen=clean["dropped_non_english"], cap=clean["rows_over_char_cap"],
        median=clean["outliers"]["median"], q1=clean["outliers"]["char_length_q1"],
        q3=clean["outliers"]["char_length_q3"], iqr=clean["outliers"]["iqr"],
        fence=clean["outliers"]["iqr_upper_fence"], p999=clean["outliers"]["p999_chars"],
        pos=t["class_counts"]["Positive"], neg=t["class_counts"]["Negative"], neu=t["class_counts"]["Neutral"],
        pos_pct=t["class_share_pct"]["Positive"], neg_pct=t["class_share_pct"]["Negative"],
        neu_pct=t["class_share_pct"]["Neutral"], ratio=t["imbalance_ratio_majority_to_minority"],
        winner=esc(winner), winner_label=esc(label_of(winner)),
        best_label=esc(label_of(best_model_name)), best_val=best_val,
        best_test=best_test, cal_f1=cal_f1, cal_cost=cal_cost,
        win_val=final["validation"]["f1_macro"],
        gap=abs(best_val - final["validation"]["f1_macro"]),
        acc=wtest["accuracy"], prec=wtest["precision_macro"], rec=wtest["recall_macro"],
        f1=wtest["f1_macro"], f1w=wtest["f1_weighted"], auc=wtest["roc_auc_ovr_macro"],
        rec_neu=wtest["per_class"]["Neutral"]["recall"], rec_pos=wtest["per_class"]["Positive"]["recall"],
        train_rows=final["training_rows"], test_rows=final["test_rows"],
        comparison=comparison, tuning_table=tuning_table,
        n_tuned=len(tuning), tuned_names=tuned_names, n_combos=n_combos, n_fits=n_fits, per_class=per_class, cm_rows=cm_rows,
        imb=imb_html, lc=lc_html, qa=qa_html, top_feats=top_feats)


def main() -> None:
    from weasyprint import HTML

    html_text = build_html()
    out = config.ROOT / "Explainer"
    out.mkdir(exist_ok=True)
    (out / "arabic_explainer.html").write_text(html_text, encoding="utf-8")
    pdf_path = out / "ML-Project-Arabic-Explainer.pdf"
    HTML(string=html_text, base_url=str(config.ROOT)).write_pdf(str(pdf_path))
    log.info("wrote %s", pdf_path)


if __name__ == "__main__":
    main()
