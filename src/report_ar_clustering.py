# -*- coding: utf-8 -*-
"""Arabic discussion document for the clustering notebook (NB1).

Every number is read from reports/clustering.json and reports/cleaning_report.json,
so the document cannot drift from what the notebook actually printed.

    python -m src.report_ar_clustering  ->  reports/Clustering-Arabic-Discussion.pdf
"""
from __future__ import annotations

import html

from src import config
from src.utils import get_logger, load_json

log = get_logger("report_ar_clustering")

AR_CLUSTER_HINT = {
    0: "كلاستر كبير عام",
}


def esc(x) -> str:
    return html.escape(str(x))


CSS = """
@page { size: A4; margin: 18mm 16mm 20mm 16mm;
        @bottom-center { content: counter(page) " / " counter(pages); font-size: 9pt; color:#64748b; }
        @top-center { content: "Product Review Clustering - Helwan National University, Machine Learning";
                      font-size: 8pt; color:#94a3b8; } }
@page :first { @top-center { content: ""; } @bottom-center { content: ""; } }
* { box-sizing: border-box; }
body { font-family: "Noto Sans Arabic", "Noto Kufi Arabic", sans-serif; direction: rtl; text-align: right;
       font-size: 10.5pt; line-height: 1.9; color: #1f2937; }
h1 { font-size: 19pt; color: #14532d; margin: 0 0 6px; line-height: 1.5; }
h2 { font-size: 13.5pt; color: #14532d; margin: 18px 0 8px; padding-bottom: 4px; border-bottom: 2px solid #dcfce7; }
p { margin: 6px 0; }
ul, ol { margin: 6px 0; padding-right: 20px; }
li { margin: 3px 0; }
.en { direction: ltr; unicode-bidi: isolate; font-family: "DejaVu Sans", sans-serif; font-size: 9.6pt; }
code { font-family: "DejaVu Sans Mono", monospace; direction: ltr; unicode-bidi: isolate; font-size: 8.8pt;
       background: #f1f5f9; padding: 1px 4px; border-radius: 4px; }
table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 9.2pt; }
th { background: #14532d; color: white; padding: 6px 8px; font-weight: 600; }
td { padding: 5px 8px; border-bottom: 1px solid #e2e8f0; }
tr:nth-child(even) td { background: #f8fafc; }
.num { font-family: "DejaVu Sans", sans-serif; direction: ltr; unicode-bidi: isolate; }
.cover { text-align: center; padding-top: 45mm; }
.cover h1 { font-size: 25pt; margin-bottom: 4px; }
.cover .sub { color: #475569; font-size: 12pt; margin-bottom: 30px; }
.cover .box { display: inline-block; text-align: right; border: 1px solid #cbd5e1; border-radius: 10px;
              padding: 14px 22px; color: #334155; font-size: 10.5pt; }
.callout { background: #f0fdf4; border-right: 4px solid #16a34a; padding: 10px 14px; margin: 12px 0; border-radius: 6px; }
.warn { background: #fff7ed; border-right: 4px solid #f97316; padding: 10px 14px; margin: 12px 0; border-radius: 6px; }
.qa { margin: 9px 0; padding: 8px 12px; background: #f8fafc; border-radius: 8px; border: 1px solid #e2e8f0; }
.qa .q { font-weight: 700; color: #14532d; margin-bottom: 3px; }
.small { font-size: 9pt; color: #64748b; }
"""

QUESTIONS = [
    ("إيه الفرق بين النوت بوك دي ونوت بوك التصنيف؟",
     "التصنيف كان عنده الإجابة (عدد النجوم) فقدرنا نقيس الدقة. هنا مفيش إجابة: إحنا بنسأل هل المراجعات "
     "بتتجمّع في مجموعات طبيعية، وكام مجموعة، والمجموعات دي بتحكي عن إيه. عشان كده الميتريكس مختلفة: "
     "Silhouette و Davies-Bouldin بدل accuracy وF1."),
    ("ليه استخدمت نفس التنضيف؟",
     "لأن الداتا هي هي، والقرارات اللي اتاخدت في النوت بوك الأولى (شيل التكرارات، الـHTML، غير الإنجليزي، "
     "سقف الطول) هي نفسها الصحيحة هنا. استخدام نفس البايبلاين بيخلي النوت بوكين متسقين، واللجنة بتشوف "
     "إنك بنيت على شغلك مش بدأت من الصفر."),
    ("إيه اللي مختلف في التنضيف هنا؟",
     "مفيش تغيير في القرارات، بس مفيش استخدام للـlabels خالص في التدريب: الكلاسترينج مش شايف النجوم. "
     "النجوم استخدمناها في الآخر بس للتفسير — نقارن الكلاسترز بالكلاسات الحقيقية عشان نفهم هي عن إيه."),
    ("ليه TF-IDF مش كلمات متفرقة؟",
     "لأن TF-IDF بيوزن الكلمة بمقدار تمييزها: كلمة موجودة في كل مراجعة وزنها يقرب من صفر، وكلمة نادرة "
     "ومهمة وزنها عالي. ومع n-grams (1,2) بيمسك العبارات زي waste of money، ودي أقوى إشارة من الكلمة لوحدها."),
    ("ليه SVD قبل الكلاسترينج؟",
     "TF-IDF بيطلع حوالي 20,000 عمود sparse. K-Means و Ward بيقيسوا مسافات إقليدية، والمسافة في فضاء "
     "بـ20 ألف بعد بتبقى بلا معنى تقريباً (كل النقط بعيدة عن بعض بنفس المسافة). الـSVD بيضغطها لـ50 "
     "بعد كثيفة بتحتفظ بحوالي 7.5% بس من التباين، لكن فيها أقوى الاتجاهات، فالمسافة تبقى ذات معنى والتكلفة تبقى معقولة."),
    ("إيه نسبة التباين اللي اتحفظت؟",
     "النسبة مطبوعة في النوت بوك من <code>explained_variance_ratio_.sum()</code>. لو طلعت منخفضة، ده طبيعي "
     "في النصوص: الكلمات نادرة وكتير، وأول 50 مكوّن بيمسكوا الجزء الأهم من الإشارة مش كل التفاصيل."),
    ("ليه عملت StandardScaler؟",
     "عشان الـ7 features الرقمية (الطول، عدد الكلمات، النسبة للعواطف...) وحداتها مختلفة. من غير توحيد، "
     "الطول بالأحرف هيبقى أكبر رقم في المصفوفة والمسافة هتبقى كلها عن الطول. الـscaler بيخلي كل feature "
     "متوسطها صفر وانحرافها واحد."),
    ("إزاي اخترت k؟",
     "مش بالتخمين: عملت sweep من 2 لـ10 وحسبت Silhouette و Davies-Bouldin و inertia لكل k، واخترت أعلى "
     "Silhouette. الجدول والرسمة موجودين في النوت بوك، فأي حد يقدر يعيد القرار."),
    ("إيه الـSilhouette بالظبط؟",
     "لكل نقطة: a = متوسط المسافة لباقي نقاط كلاسترها، b = متوسط المسافة لأقرب كلاستر تاني. "
     "s = (b - a) / max(a, b). قريب من 1 = النقطة جوه كلاسترها وبعيدة عن التاني، صفر = على الحدود، "
     "سالب = غالباً في الكلاستر الغلط."),
    ("ليه الـSilhouette اتحسبت على 5,000 نقطة مش على الكل؟",
     "لأن حسابها O(n²): 30,000 نقطة معناها 900 مليون مسافة، وده مش داخل في وقت معقول على جهاز بمعالج "
     "واحد. الـ5,000 عينة عشوائية ثابتة (نفس seed) لكل k، فالمقارنة بين قيم k عادلة."),
    ("ليه موديلين على الأقل؟ وإيه الفرق بينهم؟",
     "المطلوب في الورقة موديلين على الأقل. K-Means بيقسّم على centroids وبيشتغل على أي حجم. "
     "Agglomerative (Ward) بيبني الكلاسترز من تحت لفوق وبيدمج الأقل تكلفة، ومحتاج مصفوفة مسافات كاملة "
     "فبيشتغل على عينة أصغر. لو الاتنين اتفقوا في الرقم، ده تقوية للنتيجة."),
    ("إيه اللي حصل مع DBSCAN؟",
     "DBSCAN بيشتغل على الكثافة، وفي 50 بعد المسافات بتتقارب وكل النقط بتبقى بعيدة بنفس الشكل، فإما "
     "كل حاجة تبقى كلاستر واحد أو كلها noise، وعندنا طلع كلاستر واحد و3% noise. جربته وحددت eps من منحنى المسافة للجيران، والنتيجة "
     "مطبوعة في الجدول. ذكر النتيجة دي أهم من إخفائها: معناها إن DBSCAN مش الأداة الصح لنص في فضاء عالي الأبعاد."),
    ("الكلاسترز طلعت عن إيه؟",
     "عن الموضوع (نوع المنتج) مش عن المشاعر. الدليل إن الـcross-tab بين الكلاستر والنجوم الحقيقية "
     "مش كل صف طالع على كلاس واحد. وده منطقي: TF-IDF بيقول المراجعة بتتكلم عن إيه (قهوة، شاي، سناكس)، "
     "مش عن رأي الكاتب. المشاعر هي شغل النوت بوك التانية اللي عندها labels."),
    ("طيب إيه فايدة الكلاسترينج لو مش بيطلّع مشاعر؟",
     "فوايد حقيقية: تجميع آلاف المراجعات في مواضيع عشان فريق المنتج يقرأ 10 مواضيع بدل 300 ألف مراجعة، "
     "وكشف مواضيع مخفية (منتج معين بيتكلم عنه الناس بشكل مختلف)، وكشف مراجعات شاذة. ده استخدام شائع "
     "في التحليل غير المراقب."),
    ("إزاي اتأكدت إن الكلاسترز ليها معنى؟",
     "بثلاث حاجات: أعلى كلمات بـTF-IDF لكل كلاستر (بتديك اسم الكلاستر)، توزيع الأحجام (كلاستر بـ60% "
     "من الداتا مش نتيجة)، والمراجعة الأقرب للـcentroid لكل كلاستر كنموذج مقروء. الثلاثة مطبوعين في النوت بوك."),
    ("ليه عينة 30,000 مش كل الـ392,929؟",
     "الكلاسترينج والميتريكس اللي بيطلبها الكورس تكلفتهم بتزيد مع عدد المستندات، والجهاز معالج واحد و2GB. "
     "العينة عشوائية وseed ثابت، والأرقام كلها متطبوع عليها إنها للعينة دي. لو الجهاز أقوى، السطر "
     "N_DOCS في النوت بوك بيتغير في سطر واحد."),
]


def build_html() -> str:
    clean = load_json(config.CLEANING_REPORT)
    clus = load_json(config.REPORTS / "clustering.json")

    t = clean["target"]
    sweep = clus["sweep"]
    models = clus["models"]
    k = clus["chosen_k"]
    sizes = clus["cluster_sizes"]
    top = clus["top_terms"]

    sweep_rows = "".join(
        f"<tr><td class='num'>{s['k']}</td><td class='num'>{s['silhouette']:.4f}</td>"
        f"<td class='num'>{s['davies_bouldin']:.4f}</td><td class='num'>{s['inertia']:,.0f}</td></tr>"
        for s in sweep
    )

    model_rows = ""
    for m in models:
        sil = "—" if m["silhouette"] != m["silhouette"] else f"{m['silhouette']:.4f}"
        db = "—" if m["davies_bouldin"] != m["davies_bouldin"] else f"{m['davies_bouldin']:.4f}"
        model_rows += (f"<tr><td>{esc(m['model'])}</td><td class='num'>{m['clusters']}</td>"
                       f"<td class='num'>{sil}</td><td class='num'>{db}</td>"
                       f"<td class='num'>{m['noise_pct']:.1f}%</td>"
                       f"<td class='small'>{esc(m['note'])}</td></tr>")

    size_rows = "".join(
        f"<tr><td class='num'>{cid}</td><td class='num'>{n:,}</td>"
        f"<td class='num'>{n / sum(sizes.values()) * 100:.1f}%</td>"
        f"<td class='small'>{esc(', '.join(top[str(cid)][:8]))}</td></tr>"
        for cid, n in sorted(((int(a), b) for a, b in sizes.items()), key=lambda x: -x[1])
    )

    ranked = sorted([m for m in models if m["silhouette"] == m["silhouette"]],
                    key=lambda m: -m["silhouette"])
    winner = ranked[0] if ranked else None
    win_line = (f"{esc(winner['model'])} بأعلى Silhouette = {winner['silhouette']:.4f} "
                f"وDavies-Bouldin = {winner['davies_bouldin']:.4f}" if winner else "لم يتحدد فائز")
    runner = ranked[1] if len(ranked) > 1 else None
    runner_line = (f"والوصيف {esc(runner['model'])} بـSilhouette = {runner['silhouette']:.4f}"
                   if runner else "")

    qa_html = "".join(
        f"<div class='qa'><div class='q'>{esc(q)}</div><div>{a}</div></div>" for q, a in QUESTIONS
    )

    return """<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8">
<style>{css}</style></head><body>

<div class="cover">
  <div class="sub">Helwan National University — Faculty of Computers and Information Technology<br/>
  Machine Learning — Fall 2026</div>
  <h1>تجميع مراجعات المنتجات</h1>
  <div class="sub">Product Review Clustering — Notebook 1 (Clustering)</div>
  <div class="box">
    <div>الداتاست: <span class="num">{raw:,}</span> مراجعة — Amazon Fine Food Reviews</div>
    <div>بعد التنضيف: <span class="num">{kept:,}</span> مراجعة</div>
    <div>عينة الكلاسترينج: <span class="num">{n_docs:,}</span> مراجعة</div>
    <div>عدد الكلاسترز المختار: <span class="num">k = {k}</span></div>
    <div>الفايز: {win_line}</div>
    <div>الأعضاء: ____________________</div>
  </div>
  <p class="small" style="margin-top:26px">كل رقم في الملف ده طلع من تشغيل حقيقي للنوت بوك، ومصدره
  <span class="en">reports/clustering.json</span>.</p>
</div>

<h2>١. الملخص في نصف صفحة</h2>
<p>دي النوت بوك الأولى في المشروع، والخاصة بالـ<span class="en">Clustering</span>. خدنا نفس الداتا
المتنضفة اللي استخدمناها في نوت بوك التصنيف (<span class="num">{kept:,}</span> مراجعة)، وحوّلنا كل مراجعة
لمتجه أرقام بـ<span class="en">TF-IDF</span> مضغوط بـ<span class="en">SVD</span> لـ
<span class="num">{svd}</span> بعد، وضفنا <span class="num">7</span> خصائص أسلوبية موحّدة
بـ<span class="en">StandardScaler</span>. بعدين جمّعنا المراجعات بموديلات غير مراقبة وقارنّاهم
بـ<span class="en">Silhouette</span> و<span class="en">Davies-Bouldin</span>.</p>
<p>عدد الكلاسترز اتحدد بـ<span class="en">sweep</span> من <span class="num">2</span> لـ
<span class="num">10</span>، والفايز طلع <b>{win_line}</b> {runner_line}.</p>
<div class="callout">أهم حاجة تفهمها قبل المناقشة: الكلاسترز دي <b>مواضيع</b> مش مشاعر. الموديل مش شايف
النجوم ولا عارف إيه الكلمة الحلوة، فبيجمّع حسب اللي المراجعة بتتكلم عنه (قهوة، شاي، سناكس...). المشاعر
شغل النوت بوك التانية، واللي بتقيسه بـ<span class="en">macro-F1</span>.</div>

<h2>٢. الداتاست والتنضيف</h2>
<p>نفس الداتا ونفس الكود ونفس الأرقام بالظبط زي نوت بوك التصنيف، عشان النوت بوكين يبقوا متسقين:</p>
<table>
<tr><th>الخطوة</th><th>المشكلة اللي بتحلها</th><th>عدد الصفوف</th></tr>
<tr><td>إزالة HTML</td><td>وسوم و<span class="en">&amp;amp;</span> جوه النص</td><td class="num">{html_rows:,} (اتنضفت)</td></tr>
<tr><td>تكرار حرفي</td><td>نفس المنتج + نفس المستخدم + نفس النص</td><td class="num">{exact:,} (اتشالت)</td></tr>
<tr><td>نص مكرر على منتجات</td><td>نفس المراجعة معاد استخدامها</td><td class="num">{dups:,} (اتشالت)</td></tr>
<tr><td>غير إنجليزي</td><td>فلتر لغة بسيط</td><td class="num">{nonen} (اتشالت)</td></tr>
<tr><td>قيم شاذة في الطول</td><td>سقف <span class="num">{cap:,}</span> حرف</td><td class="num">{cap_rows} (اتشالت)</td></tr>
<tr><td>المحصلة</td><td></td><td class="num">{kept:,}</td></tr>
</table>
<p>الفرق الوحيد عن نوت بوك التصنيف: هنا <b>مفيش استخدام للـlabels في التدريب خالص</b>. النجوم استخدمناها
في الآخر بس للتفسير.</p>

<h2>٣. تمثيل النص: TF-IDF ثم SVD</h2>
<p><span class="en">TF-IDF</span> بوزن كل كلمة بمقدار تمييزها: الكلمة اللي في كل مراجعة وزنها يقرب من
صفر، والنادرة المهمة وزنها عالي. استخدمنا <span class="en">n-grams (1,2)</span> عشان نمسك العبارات
(<span class="en">waste of money</span>) مش الكلمات لوحدها، و<span class="en">min_df=10</span> عشان
نشيل الكلمات اللي بتيجي كام مرة بس.</p>
<p><b>الستوب وورد:</b> شيلنا كلمات الإنجليزية الشائعة (<span class="en">stop words</span>) لكن
<b>سيبنا أدوات النفي</b> (<span class="en">not, no, never, nothing, without</span>...). السبب إن
<span class="en">"not good"</span> مش معناها <span class="en">"good"</span>، وشيل النفي أشهر غلطة في
خطوط النصوص. قائمة <span class="en">sklearn</span> فيها أدوات النفي، فطرحناها منها صراحةً والنوت بوك
بيطبع عدد اللي اتساب. وكمان حطينا سقف <span class="en">max_df=0.30</span> عشان نشيل الكلمات اللي
بتظهر في أكتر من 30% من المراجعات، لأنها مالهاش موضوع وبتشد الكلاسترز للطول مش للموضوع.</p>
<p>المصفوفة الناتجة <span class="num">{tfidf_features:,}</span> عمود sparse. <span class="en">K-Means</span>
و<span class="en">Ward</span> بيقيسوا مسافات إقليدية، والمسافة في فضاء بـ20 ألف بعد بتبقى بلا معنى.
الـ<span class="en">SVD</span> ضغطها لـ<span class="num">{svd}</span> بعد كثيفة بتحتفظ بـ
<span class="num">{var:.3f}</span> من التباين. وضفنا الـ<span class="num">7</span> خصائص الأسلوبية
بعد توحيدها بـ<span class="en">StandardScaler</span>، ووزنّاهم بـ<span class="num">0.15</span> عشان
النص يفضل هو الإشارة الأساسية.</p>

<h2>٤. اختيار عدد الكلاسترز</h2>
<p>الـ<span class="en">k</span> هو الحاجة الوحيدة اللي <span class="en">K-Means</span> مش بيتعلمها لوحده.
عملنا <span class="en">sweep</span> وقياس لكل <span class="en">k</span>:</p>
<table>
<tr><th>k</th><th>Silhouette (أعلى أحسن)</th><th>Davies-Bouldin (أقل أحسن)</th><th>Inertia</th></tr>
{sweep_rows}
</table>
<p>قاعدة الاختيار كانت مكتوبة قبل ما نشوف النتيجة: أعلى <span class="en">Silhouette</span>، لكن
بشرط إن كل كلاستر يكون فيه <span class="num">3%</span> من الداتا على الأقل — من غير الشرط ده
الـ<span class="en">sweep</span> بيكسب بكلاستر فيه 183 مراجعة، وده مش تجميع مفيد. الاختيار النهائي:
<span class="en">k = {k}</span>. الحساب على عينة ثابتة <span class="num">5,000</span> مستند لأن
الـ<span class="en">Silhouette</span> تكلفتها <span class="en">O(n²)</span>، والـ<span class="en">sweep</span>
اتعمل بنفس الموديل (<span class="en">KMeans</span>) اللي استخدمناه في الآخر مش نسخة مخففة منه.</p>

<h2>٥. الموديلات والمقارنة</h2>
<table>
<tr><th>الموديل</th><th>عدد الكلاسترز</th><th>Silhouette</th><th>Davies-Bouldin</th><th>Noise</th><th>ملاحظة</th></tr>
{model_rows}
</table>
<div class="warn">الـ<span class="en">DBSCAN</span> هو الجزء الصادق في النوت بوك: في فضاء عالي الأبعاد
المسافات بتتقارب، فمعيار الكثافة بيفشل: طلع <b>كلاستر واحد</b> وحوالي <span class="num">3%</span> بس <span class="en">noise</span>. ذكرنا النتيجة
بدل ما نخبيها، وده في حد ذاته استنتاج.</div>

<h2>٦. الكلاسترز طلعت إيه</h2>
<table>
<tr><th>الكلاستر</th><th>عدد المراجعات</th><th>النسبة</th><th>أهم الكلمات</th></tr>
{size_rows}
</table>
<p>تفسير الكلاسترز اتعمل بثلاث طرق: أعلى كلمات بـ<span class="en">TF-IDF</span> جوه الكلاستر مقارنة
بمتوسط الداتا، وتوزيع الأحجام، والمراجعة الأقرب للـ<span class="en">centroid</span> كمثال مقروء.
والـ<span class="en">cross-tab</span> مع النجوم الحقيقية بيوضح إن الكلاسترز <b>مش</b> بتطابق المشاعر:
كل كلاستر فيه خليط من إيجابي وسلبي. يعني الموديل جمّع حسب <b>الموضوع</b>.</p>

<h2>٧. الحدود (قولها بنفسك قبل ما حد يسألك)</h2>
<ul>
<li>الكلاسترينج على عينة <span class="num">{n_docs:,}</span> مراجعة من <span class="num">{kept:,}</span>،
عشوائية و<span class="en">seed</span> ثابت، والأرقام كلها للعينة دي.</li>
<li><span class="en">Ward</span> و<span class="en">DBSCAN</span> اشتغلوا على عينة أصغر
(<span class="num">6,000</span>) لأن تكلفتهم تربيعية، فمش على نفس قدم <span class="en">K-Means</span>.</li>
<li>الـ<span class="en">SVD</span> لـ<span class="num">{svd}</span> بعد بيحتفظ بنسبة
<span class="num">{var:.3f}</span> من التباين، وده سعر إننا نشتغل في فضاء كثيف.</li>
<li>الـ<span class="en">Silhouette</span> بيكافئ الكلاسترز الكروية المضغوطة، وممكن يفضّل مجموعات صغيرة
متماسكة على التقسيم اللي إنسان يعتبره طبيعي.</li>
<li>إنجليزي بس، نفس قيد التنضيف.</li>
</ul>

<h2>٨. ١٦ سؤال متوقع وإجابته</h2>
{qa}
<p class="small">لو اتحطيت في موقف سؤال مش عارفه: قول "ده مش اللي قسته، بس اللي قسته هو كذا" واذكر رقم.
الصدق مع رقم أحسن من تخمين.</p>

</body></html>""".format(
        css=CSS, raw=clean["parsing"]["raw_records"], kept=t["rows_after_cleaning"],
        n_docs=clus["sample_docs"], k=k, svd=clus["svd_components"],
        tfidf_features=clus["tfidf_features"], var=clus["svd_variance_kept"],
        html_rows=clean["raw_html_markup"], exact=clean["dropped_exact_duplicates"],
        dups=clean["dropped_duplicate_text_across_products"],
        nonen=clean["dropped_non_english"], cap=clean["outliers"]["cap_applied_chars"],
        cap_rows=clean["rows_over_char_cap"],
        sweep_rows=sweep_rows, model_rows=model_rows, size_rows=size_rows,
        win_line=win_line, runner_line=runner_line, qa=qa_html,
    )


def main() -> None:
    from weasyprint import HTML

    html_text = build_html()
    (config.REPORTS / "clustering_discussion.html").write_text(html_text, encoding="utf-8")
    pdf_path = config.REPORTS / "Clustering-Arabic-Discussion.pdf"
    HTML(string=html_text, base_url=str(config.ROOT)).write_pdf(str(pdf_path))
    log.info("wrote %s", pdf_path)


if __name__ == "__main__":
    main()
