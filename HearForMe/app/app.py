"""HearForMe — Gradio arayüzü (notebook bölüm 15.3)."""
import html
import gradio as gr

from inference import MODEL_NAME, analyze


# --------------------------------------------------
# SVG İKONLAR
# --------------------------------------------------

def icon(name, size=24):

    paths = {

        "audio": """
            <path d="M2 10v4 M6 6v12 M10 2v20
                     M14 5v14 M18 8v8 M22 11v2"/>
        """,

        "mic": """
            <rect x="9" y="2" width="6"
                  height="13" rx="3"/>
            <path d="M5 10v2a7 7 0 0 0 14 0v-2
                     M12 19v3 M8 22h8"/>
        """,

        "chart": """
            <rect x="3" y="12" width="4" height="9"/>
            <rect x="10" y="7" width="4" height="14"/>
            <rect x="17" y="2" width="4" height="19"/>
        """,

        "clock": """
            <circle cx="12" cy="12" r="9"/>
            <path d="M12 6v6l4 2"/>
        """,

        "chip": """
            <rect x="6" y="6" width="12"
                  height="12" rx="2"/>
            <path d="M9 2v4 M15 2v4 M9 18v4 M15 18v4
                     M2 9h4 M2 15h4 M18 9h4 M18 15h4"/>
        """,

        "layers": """
            <path d="M12 2 2 7l10 5 10-5-10-5
                     M2 12l10 5 10-5
                     M2 17l10 5 10-5"/>
        """,

        "info": """
            <circle cx="12" cy="12" r="9"/>
            <path d="M12 11v6 M12 7h.01"/>
        """,

        "bell": """
            <path d="M18 8a6 6 0 0 0-12 0
                     c0 7-3 7-3 9h18
                     c0-2-3-2-3-9
                     M10 21h4"/>
        """,

        "alert": """
            <path d="M12 3 2 21h20L12 3z
                     M12 9v5 M12 17h.01"/>
        """,

        "question": """
            <circle cx="12" cy="12" r="9"/>
            <path d="M9 9a3 3 0 1 1 5 2
                     c-2 1-2 2-2 3
                     M12 17h.01"/>
        """,

        "list": """
            <path d="M9 5h12 M9 12h12 M9 19h12
                     M3 5h.01 M3 12h.01 M3 19h.01"/>
        """
    }

    return f"""
    <svg width="{size}" height="{size}"
         viewBox="0 0 24 24"
         fill="none"
         stroke="currentColor"
         stroke-width="1.8"
         stroke-linecap="round"
         stroke-linejoin="round"
         aria-hidden="true">
        {paths.get(name, paths["info"])}
    </svg>
    """


# --------------------------------------------------
# TEK EKRANLIK KOMPAKT TASARIM
# --------------------------------------------------

css = """

:root, .light, .dark, .gradio-container {

    color-scheme: light !important;

    --body-background-fill: #FFFFFF !important;
    --body-text-color: #10212B !important;
    --body-text-color-subdued: #52636B !important;

    --background-fill-primary: #FFFFFF !important;
    --background-fill-secondary: #EDF5F3 !important;

    --block-background-fill: transparent !important;
    --block-border-width: 0px !important;
    --block-border-color: transparent !important;
    --block-shadow: none !important;

    --border-color-primary: #DFE7E6 !important;

    --input-background-fill: #EDF5F3 !important;
    --input-border-color: transparent !important;
    --input-shadow: none !important;

    --button-primary-background-fill: #075E58 !important;
    --button-primary-background-fill-hover: #064D48 !important;
    --button-primary-text-color: #FFFFFF !important;
    --button-primary-border-color: transparent !important;
    --button-primary-shadow: none !important;

    --button-secondary-background-fill: #E8F2F0 !important;
    --button-secondary-text-color: #075E58 !important;
    --button-secondary-border-color: transparent !important;
    --button-secondary-shadow: none !important;
}

* {
    box-sizing: border-box;
}

html, body {
    margin: 0 !important;
    padding: 0 !important;
    background: #FFFFFF !important;
    color: #10212B !important;
}

.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
    padding: 8px 24px !important;
    background: #FFFFFF !important;
    font-family: Inter, Arial, sans-serif !important;
    gap: 4px !important;
    min-height: 0 !important;
}

.gradio-container .contain,
.gradio-container .main {
    gap: 5px !important;
    min-height: 0 !important;
}

.block, .form, .panel, .gr-group {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
}

.gradio-container .block {
    padding: 0 !important;
}

.gradio-container .gap {
    gap: 5px !important;
}

button {
    background-image: none !important;
    box-shadow: none !important;
}

button:focus-visible {
    outline: 3px solid #369C91 !important;
    outline-offset: 2px;
}


/* ÜST NAVİGASYON */

.hf-nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 0 8px;
    border-bottom: 1px solid #DFE7E6;
}

.hf-brand-group {
    display: flex;
    align-items: center;
    gap: 10px;
}

.hf-logo {
    display: flex;
    color: #078478;
}

.hf-brand {
    color: #10212B;
    font-size: 24px;
    font-weight: 750;
    letter-spacing: -1px;
}

.hf-nav-description {
    font-size: 12px;
    color: #52636B;
    padding-left: 14px;
    margin-left: 4px;
    border-left: 1px solid #DFE7E6;
}

.hf-about {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: #52636B;
    text-decoration: none;
}


/* ANA BAŞLIK */

.hf-hero {
    padding: 10px 0 8px;
}

.hf-hero h1 {
    color: #10212B !important;
    font-size: 28px !important;
    font-weight: 750 !important;
    letter-spacing: -1px;
    line-height: 1.2;
    margin: 0 0 5px !important;
}

.hf-hero p {
    color: #52636B !important;
    font-size: 12px;
    line-height: 1.4;
    margin: 0 !important;
    max-width: 950px;
}


/* ANA YERLEŞİM */

#main-layout {
    gap: 32px !important;
    align-items: flex-start !important;
    margin: 6px 0 8px !important;
}

#input-section,
#result-section {
    min-width: 280px !important;
    gap: 5px !important;
}

.hf-section-heading {
    display: flex;
    align-items: center;
    gap: 8px;
    color: #075E58;
    margin-bottom: 3px;
}

.hf-section-heading h2 {
    font-size: 20px !important;
    color: #10212B !important;
    font-weight: 700 !important;
    margin: 0 !important;
}

.hf-section-description {
    font-size: 12px;
    color: #52636B;
    line-height: 1.4;
    margin-bottom: 3px;
}


/* SES GİRİŞ ALANI */

#input-tabs {
    border: none !important;
    box-shadow: none !important;
}

#input-tabs .tab-nav {
    background: #EDF3F2 !important;
    border: none !important;
    border-radius: 7px !important;
    padding: 2px !important;
    gap: 4px !important;
}

#input-tabs .tab-nav button {
    flex: 1 !important;
    border: none !important;
    border-radius: 5px !important;
    color: #075E58 !important;
    font-size: 13px !important;
    padding: 6px 8px !important;
}

#input-tabs .tab-nav button.selected,
#input-tabs .tab-nav button[aria-selected="true"] {
    background: #075E58 !important;
    color: #FFFFFF !important;
}

#input-tabs .tabitem {
    padding: 4px 0 !important;
}

#audio-input,
#upload-input {
    background: #EDF5F3 !important;
    border: none !important;
    border-radius: 9px !important;
    padding: 5px !important;
    min-height: 110px !important;
}

#audio-input .wrap,
#upload-input .wrap {
    border: none !important;
    min-height: 0 !important;
}

#audio-input canvas,
#upload-input canvas {
    max-height: 70px !important;
}

.hf-analyze {
    background: #075E58 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 7px !important;
    min-height: 34px !important;
    padding: 6px !important;
    font-size: 14px !important;
    font-weight: 650 !important;
}

.hf-analyze:hover {
    background: #064D48 !important;
}

#clear-button {
    background: #E8F2F0 !important;
    color: #075E58 !important;
    border: none !important;
    border-radius: 7px !important;
    min-height: 30px !important;
    padding: 5px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
}

.hf-input-note {
    color: #52636B;
    font-size: 11px;
    line-height: 1.4;
}


/* BAŞLANGIÇ EKRANI */

.hf-empty {
    min-height: 190px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 8px;
}

.hf-empty-icon {
    width: 48px;
    height: 48px;
    border-radius: 50%;
    background: #E8F2F0;
    color: #075E58;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 8px;
}

.hf-empty h3 {
    color: #10212B;
    font-size: 18px;
    font-weight: 650;
    margin: 0 0 6px;
}

.hf-empty p {
    color: #52636B;
    font-size: 12px;
    line-height: 1.4;
    max-width: 280px;
    margin: 0;
}


/* BİLDİRİM KARTI */

.hf-notification {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 12px;
    border-radius: 9px;
    margin-bottom: 8px;
}

.hf-notification-icon {
    width: 40px;
    height: 40px;
    flex-shrink: 0;
    border-radius: 50%;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
}

.hf-priority {
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 2px;
}

.hf-sound-name {
    color: #10212B;
    font-size: 22px;
    font-weight: 750;
    letter-spacing: -0.6px;
    line-height: 1.2;
    margin-bottom: 3px;
}

.hf-message {
    color: #42535D;
    font-size: 12px;
    line-height: 1.4;
}


/* GÜVEN SKORU */

.hf-confidence-heading {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 5px;
}

.hf-confidence-label {
    color: #10212B;
    font-size: 13px;
    font-weight: 600;
}

.hf-confidence-value {
    color: #10212B;
    font-size: 24px;
    font-weight: 750;
    letter-spacing: -0.8px;
}

.hf-progress-track {
    height: 7px;
    border-radius: 4px;
    background: #E7ECEB;
    overflow: hidden;
}

.hf-progress-fill {
    height: 100%;
    border-radius: 4px;
}


/* TAHMİN SONUÇLARI */

.hf-predictions {
    border-top: 1px solid #DFE7E6;
    padding-top: 8px;
    margin-top: 8px;
}

.hf-predictions-heading {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 14px;
    font-weight: 700;
    color: #10212B;
    margin-bottom: 8px;
}

.hf-predictions-heading svg {
    color: #075E58;
}

.hf-prediction-row {
    display: grid;
    grid-template-columns: minmax(110px, 1.3fr) 1.6fr 60px;
    gap: 10px;
    align-items: center;
    margin-bottom: 7px;
}

.hf-prediction-name {
    font-size: 12px;
    font-weight: 600;
    color: #10212B;
}

.hf-prediction-score {
    text-align: right;
    color: #334751;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
}

.hf-analysis-time {
    display: flex;
    align-items: center;
    gap: 7px;
    color: #52636B;
    font-size: 11px;
    border-top: 1px solid #DFE7E6;
    padding-top: 6px;
    margin-top: 6px;
}


/* TEKNİK BİLGİLER */

.hf-technical-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    padding: 9px 0;
    border-top: 1px solid #DFE7E6;
}

.hf-tech-item {
    display: flex;
    align-items: center;
    gap: 9px;
    padding-left: 14px;
    border-left: 1px solid #DFE7E6;
}

.hf-tech-item:first-child {
    border-left: none;
    padding-left: 0;
}

.hf-tech-icon {
    color: #075E58;
    display: flex;
    align-items: center;
}

.hf-tech-label {
    color: #52636B;
    font-size: 11px;
    margin-bottom: 2px;
}

.hf-tech-value {
    color: #10212B;
    font-size: 17px;
    font-weight: 700;
}


/* GÜVENLİK AÇIKLAMASI */

.hf-safety-note {
    display: flex;
    align-items: center;
    gap: 8px;
    background: #E8F2F0;
    color: #244943;
    border-radius: 7px;
    padding: 7px 10px;
    font-size: 11px;
    line-height: 1.4;
}

.hf-safety-note svg {
    flex-shrink: 0;
}

.hf-footer {
    text-align: center;
    color: #687A82;
    font-size: 10px;
    padding: 5px 0 0;
}

footer {
    display: none !important;
}


/* GRADIO 6 UYUMU: varsayılan stiller simge ve sekme renklerini eziyor */

.hf-notification-icon svg, .hf-notification-icon svg * { color: #FFFFFF !important; }

.hf-logo svg, .hf-logo svg * { color: #078478 !important; }

.hf-section-heading svg, .hf-section-heading svg *,
.hf-empty-icon svg, .hf-empty-icon svg *,
.hf-predictions-heading svg, .hf-predictions-heading svg *,
.hf-tech-icon svg, .hf-tech-icon svg * { color: #075E58 !important; }

#input-tabs button[role="tab"] { color: #075E58 !important; }

#input-tabs button[role="tab"][aria-selected="true"] {
    background: #075E58 !important;
    color: #FFFFFF !important;
    border-radius: 7px 7px 0 0 !important;
}

#input-tabs button[role="tab"][aria-selected="true"]::after {
    background: #075E58 !important;
}


/* KISA MASAÜSTÜ EKRANLARI */

@media (min-width: 900px) and (max-height: 800px) {

    .gradio-container {
        padding: 5px 24px !important;
    }

    .hf-nav {
        padding-bottom: 5px !important;
    }

    .hf-hero {
        padding: 7px 0 5px !important;
    }

    .hf-hero h1 {
        font-size: 25px !important;
    }

    #main-layout {
        gap: 28px !important;
        margin: 3px 0 5px !important;
    }

    #audio-input,
    #upload-input {
        min-height: 100px !important;
        padding: 4px !important;
    }

    #audio-input canvas,
    #upload-input canvas {
        max-height: 60px !important;
    }

    .hf-notification {
        padding: 8px 10px !important;
        margin-bottom: 6px !important;
    }

    .hf-empty {
        min-height: 170px !important;
    }

    .hf-predictions {
        padding-top: 6px !important;
        margin-top: 6px !important;
    }

    .hf-prediction-row {
        margin-bottom: 5px !important;
    }

    .hf-technical-grid {
        padding: 7px 0 !important;
    }

    .hf-safety-note {
        padding: 6px 9px !important;
    }
}


/* MOBİL VE KÜÇÜK EKRANLAR */

@media (max-width: 760px) {

    .gradio-container {
        padding: 12px !important;
    }

    .hf-nav-description {
        display: none;
    }

    .hf-brand {
        font-size: 22px;
    }

    .hf-hero h1 {
        font-size: 24px !important;
    }

    #main-layout {
        flex-direction: column !important;
        gap: 20px !important;
    }

    #input-section,
    #result-section {
        width: 100% !important;
        min-width: 0 !important;
    }

    .hf-technical-grid {
        grid-template-columns: repeat(2, 1fr);
        row-gap: 12px;
    }

    .hf-tech-item {
        border-left: none;
        padding-left: 0;
    }

    .hf-prediction-row {
        grid-template-columns: minmax(90px, 1fr) 1fr 55px;
        gap: 8px;
    }
}

"""


# --------------------------------------------------
# TÜRKÇE DİL AYARLARI
# --------------------------------------------------

head = """
<meta name="google" content="notranslate">
<meta http-equiv="Content-Language" content="tr">
"""

language_js = """
() => {
    document.documentElement.lang = "tr";
    document.documentElement.setAttribute("translate", "no");
    document.documentElement.classList.add("notranslate");
    document.body.setAttribute("translate", "no");
}
"""


# --------------------------------------------------
# BAŞLANGIÇ EKRANI
# --------------------------------------------------

initial_result = f"""
<div class="hf-empty notranslate"
     lang="tr"
     translate="no"
     role="status">

    <div class="hf-empty-icon">
        {icon("audio", 28)}
    </div>

    <h3>Analiz bekleniyor</h3>

    <p>
        Bir ses kaydedin veya ses dosyası yükleyin.
        Analiz sonuçları burada görüntülenecektir.
    </p>

</div>
"""


# --------------------------------------------------
# BİLDİRİM TASARIMLARI
# --------------------------------------------------

status_styles = {

    "critical_alert": {
        "background": "#FDECEC",
        "color": "#B91C1C",
        "icon": "alert",
        "title": "P1 — Kritik"
    },

    "possible_critical": {
        "background": "#FFF3DF",
        "color": "#B45309",
        "icon": "alert",
        "title": "P1 — Olası kritik ses"
    },

    "attention_alert": {
        "background": "#FFF1E3",
        "color": "#C65A08",
        "icon": "bell",
        "title": "P2 — Dikkat"
    },

    "information": {
        "background": "#EAF2FF",
        "color": "#1D4ED8",
        "icon": "info",
        "title": "P3 — Bilgi"
    },

    "uncertain": {
        "background": "#F0F3F5",
        "color": "#475569",
        "icon": "question",
        "title": "Belirsiz ses"
    }
}


def format_percent(value):
    return f"%{value * 100:.2f}".replace(".", ",")


# --------------------------------------------------
# ANALİZ SONUÇLARININ GÖSTERİLMESİ
# --------------------------------------------------

def render_result(result):

    if result["silent"]:

        return f"""
        <div class="hf-empty"
             lang="tr"
             translate="no"
             role="status">

            <div class="hf-empty-icon">
                {icon("audio", 28)}
            </div>

            <h3>Ses algılanamadı</h3>

            <p>
                Lütfen yeni bir ses kaydı oluşturun.
            </p>

        </div>
        """

    notification = result["notification"]
    status = notification["status"]

    style = status_styles.get(
        status,
        status_styles["uncertain"]
    )

    confidence = float(notification["confidence"])

    color = style["color"]
    background = style["background"]

    title = html.escape(style["title"])

    if status == "uncertain":

        sound_name = "Belirsiz ses"

        message = (
            "Model güvenilir bir sınıflandırma yapamadı. "
            "Yeni bir kayıt ile tekrar deneyebilirsiniz."
        )

    else:

        sound_name = notification["label_tr"]
        message = notification["message"]

    sound_name = html.escape(sound_name)
    message = html.escape(message)

    predictions_html = ""

    prediction_colors = [
        "#075E58",
        "#58B5AA",
        "#91CFC7"
    ]

    for rank, prediction in enumerate(
        result["top3"],
        start=1
    ):

        score = float(prediction["confidence"])
        name = html.escape(prediction["label"])
        bar_color = prediction_colors[rank - 1]

        predictions_html += f"""
        <div class="hf-prediction-row">

            <div class="hf-prediction-name">
                {rank}. {name}
            </div>

            <div class="hf-progress-track">

                <div class="hf-progress-fill"
                     style="width:{score * 100:.2f}%;
                            background:{bar_color};">
                </div>

            </div>

            <div class="hf-prediction-score">
                {format_percent(score)}
            </div>

        </div>
        """

    elapsed = (
        f"{result['elapsed_ms']:.2f}"
        .replace(".", ",")
    )

    return f"""
    <div lang="tr"
         translate="no"
         class="notranslate"
         role="status"
         aria-live="polite">

        <div class="hf-notification"
             style="background:{background};">

            <div class="hf-notification-icon"
                 style="background:{color};">

                {icon(style["icon"], 23)}

            </div>

            <div>

                <div class="hf-priority"
                     style="color:{color};">

                    {title}

                </div>

                <div class="hf-sound-name">
                    {sound_name}
                </div>

                <div class="hf-message">
                    {message}
                </div>

            </div>

        </div>

        <div class="hf-confidence-heading">

            <div class="hf-confidence-label">
                Model Güven Skoru
            </div>

            <div class="hf-confidence-value">
                {format_percent(confidence)}
            </div>

        </div>

        <div class="hf-progress-track">

            <div class="hf-progress-fill"
                 style="width:{confidence * 100:.2f}%;
                        background:{color};">
            </div>

        </div>

        <div class="hf-predictions">

            <div class="hf-predictions-heading">

                {icon("list", 18)}

                En Yüksek 3 Tahmin

            </div>

            {predictions_html}

        </div>

        <div class="hf-analysis-time">

            {icon("clock", 16)}

            İşleme ve tahmin süresi: {elapsed} ms

        </div>

    </div>
    """


# --------------------------------------------------
# MODEL BAĞLANTISI
# --------------------------------------------------

def predict(audio_path):

    if audio_path is None:

        raise gr.Error(
            "Lütfen ses kaydedin veya ses dosyası yükleyin."
        )

    try:
        result = analyze(audio_path)
    except Exception as error:
        print("HearForMe analiz hatası:", repr(error), flush=True)
        raise gr.Error("Ses analizi tamamlanamadı.")

    return render_result(result)


# --------------------------------------------------
# SAYFA YERLEŞİMİ
# --------------------------------------------------

with gr.Blocks(

    title="HearForMe",
    analytics_enabled=False

) as demo:

    # ÜST NAVİGASYON

    gr.HTML(f"""
    <div lang="tr" translate="no" class="notranslate">

        <nav class="hf-nav">

            <div class="hf-brand-group">

                <div class="hf-logo">
                    {icon("audio", 28)}
                </div>

                <div class="hf-brand">
                    HearForMe
                </div>

                <div class="hf-nav-description">
                    Çevresel Ses Tanıma Sistemi
                </div>

            </div>

            <a class="hf-about" href="#project-info">

                {icon("info", 16)}

                Proje Hakkında

            </a>

        </nav>

        <div class="hf-hero">

            <h1>Çevrenizdeki sesleri algılayın.</h1>

            <p>
                HearForMe, çevresel sesleri yapay zekâ ile
                tanımlayarak işitme engelli bireyler için
                anlaşılır görsel bildirimlere dönüştürür.
            </p>

        </div>

    </div>
    """)


    # ANA UYGULAMA ALANI

    with gr.Row(elem_id="main-layout"):

        # SOL: SES GİRİŞİ

        with gr.Column(
            scale=1,
            elem_id="input-section"
        ):

            gr.HTML(f"""
            <div lang="tr" translate="no">

                <div class="hf-section-heading">

                    {icon("mic", 22)}

                    <h2>Ses Girişi</h2>

                </div>

                <div class="hf-section-description">

                    Analiz etmek istediğiniz sesi kaydedin
                    veya bir ses dosyası yükleyin.

                </div>

            </div>
            """)

            with gr.Tabs(elem_id="input-tabs"):

                with gr.Tab("Mikrofon ile Kaydet"):

                    microphone_input = gr.Audio(

                        sources=["microphone"],
                        type="filepath",
                        label="Mikrofon kaydı",
                        show_label=False,
                        elem_id="audio-input"

                    )

                    microphone_analyze = gr.Button(

                        "Sesi Analiz Et",
                        variant="primary",
                        elem_classes=["hf-analyze"]

                    )

                with gr.Tab("Dosya Yükle"):

                    file_input = gr.Audio(

                        sources=["upload"],
                        type="filepath",
                        label="Ses dosyası",
                        show_label=False,
                        elem_id="upload-input"

                    )

                    file_analyze = gr.Button(

                        "Sesi Analiz Et",
                        variant="primary",
                        elem_classes=["hf-analyze"]

                    )

            clear_button = gr.Button(

                "Temizle",
                elem_id="clear-button"

            )

            gr.HTML("""
            <div class="hf-input-note"
                 lang="tr"
                 translate="no">

                Kaydın en yüksek enerjili 5 saniyelik
                bölümü analiz edilir. Daha kısa kayıtlar
                5 saniyeye tamamlanır.

            </div>
            """)


        # SAĞ: ANALİZ SONUCU

        with gr.Column(
            scale=1,
            elem_id="result-section"
        ):

            gr.HTML(f"""
            <div lang="tr" translate="no">

                <div class="hf-section-heading">

                    {icon("chart", 22)}

                    <h2>Analiz Sonucu</h2>

                </div>

                <div class="hf-section-description">

                    Algılanan ses, bildirim önceliği
                    ve model güven skorları.

                </div>

            </div>
            """)

            result_output = gr.HTML(
                value=initial_result
            )


    # TEKNİK BİLGİLER VE GÜVENLİK AÇIKLAMASI

    gr.HTML(f"""
    <div id="project-info"
         lang="tr"
         translate="no"
         class="notranslate">

        <div class="hf-technical-grid">

            <div class="hf-tech-item">

                <div class="hf-tech-icon">
                    {icon("chip", 25)}
                </div>

                <div>
                    <div class="hf-tech-label">
                        Model
                    </div>
                    <div class="hf-tech-value">
                        {MODEL_NAME}
                    </div>
                </div>

            </div>

            <div class="hf-tech-item">

                <div class="hf-tech-icon">
                    {icon("layers", 25)}
                </div>

                <div>
                    <div class="hf-tech-label">
                        Ses Kategorisi
                    </div>
                    <div class="hf-tech-value">
                        50 sınıf
                    </div>
                </div>

            </div>

            <div class="hf-tech-item">

                <div class="hf-tech-icon">
                    {icon("audio", 25)}
                </div>

                <div>
                    <div class="hf-tech-label">
                        Örnekleme Hızı
                    </div>
                    <div class="hf-tech-value">
                        16 kHz
                    </div>
                </div>

            </div>

            <div class="hf-tech-item">

                <div class="hf-tech-icon">
                    {icon("clock", 25)}
                </div>

                <div>
                    <div class="hf-tech-label">
                        Analiz Penceresi
                    </div>
                    <div class="hf-tech-value">
                        5 saniye
                    </div>
                </div>

            </div>

        </div>

        <div class="hf-safety-note">

            {icon("info", 18)}

            <div>

                <strong>Not:</strong>

                Bu uygulama bir araştırma prototipidir.
                Acil durum ve güvenlik sistemlerinin
                yerine kullanılmamalıdır.

            </div>

        </div>

        <div class="hf-footer">

            HearForMe · Derin Öğrenme Araştırma Projesi · 2026

        </div>

    </div>
    """)


    # BUTON İŞLEMLERİ

    microphone_analyze.click(

        fn=predict,
        inputs=microphone_input,
        outputs=result_output,
        concurrency_limit=1,
        concurrency_id="hearforme_inference"

    )

    file_analyze.click(

        fn=predict,
        inputs=file_input,
        outputs=result_output,
        concurrency_limit=1,
        concurrency_id="hearforme_inference"

    )

    clear_button.click(

        fn=lambda: (
            None,
            None,
            initial_result
        ),

        outputs=[
            microphone_input,
            file_input,
            result_output
        ]

    )


# --------------------------------------------------
# GRADIO SUNUCUSU
# --------------------------------------------------

if __name__ == "__main__":
    demo.queue()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        max_file_size="20mb",
        css=css,
        head=head,
        js=language_js,
        theme=gr.themes.Default(),
    )
