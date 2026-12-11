"""
Tableau de bord du jumeau décisionnel.

Lancer (l'API doit tourner) :
    uvicorn api.main:app --reload
    streamlit run dashboard/app.py
"""
import os
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
TEAL, PURPLE, RED, GREY = "#0F6E56", "#534AB7", "#A32D2D", "#888780"
NOMS = {"tomate": "Tomate", "oignon": "Oignon sec", "ble_dur": "Blé dur"}
_auj = date.today()
_lundi_courant = _auj - timedelta(days=_auj.weekday())
_semis_ble = date(_auj.year if _auj >= date(_auj.year, 11, 15) else _auj.year - 1, 11, 15)
# Blé dur : la saison en cours (capteurs simulés en temps réel). Tomate et oignon : saisons passées.
SEMIS_DEFAUT = {"tomate": date(2022, 4, 15), "oignon": date(2021, 4, 1), "ble_dur": _semis_ble}
LUNDI_DEFAUT = {"tomate": date(2022, 7, 4), "oignon": date(2021, 6, 7),
                "ble_dur": max(_lundi_courant, _semis_ble)}

st.set_page_config(page_title="Jumeau décisionnel pour l'eau", page_icon="💧", layout="wide")


JOURS = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]


def nombre(x, dec=0):
    return f"{x:,.{dec}f}".replace(",", " ").replace(".", ",")


# ------------------------------------------------------------------ barre latérale
with st.sidebar:
    st.header("Parcelle")
    culture = st.selectbox("Culture", list(NOMS), format_func=NOMS.get)
    semis = st.date_input("Date de semis", SEMIS_DEFAUT[culture], format="DD/MM/YYYY")
    lundi = st.date_input("Semaine du lundi", LUNDI_DEFAUT[culture], format="DD/MM/YYYY")
    st.header("Risque")
    seuil = st.slider("Probabilité de stress acceptée", 0.0, 0.5, 0.20, 0.05, format="%.2f")
    n = st.select_slider("Nombre de scénarios", [300, 500, 1000, 2000], value=1000)
    mode = st.radio("Volumes testés", ["Automatique", "Manuel"], horizontal=True)
    volumes = None
    if mode == "Manuel":
        txt = st.text_input("Volumes (m³/ha, séparés par des virgules)", "0,150,300,450,600",
                            help="Valide avec Entrée : le calcul se relance tout seul.")
        try:
            volumes = sorted({int(v) for v in txt.replace(" ", "").split(",") if v})
        except ValueError:
            st.error("Écris uniquement des nombres entiers séparés par des virgules, par exemple 0,200,400.")
            st.stop()
        if not volumes or min(volumes) < 0:
            st.error("Indique au moins un volume positif ou nul.")
            st.stop()
    st.header("Capteurs IoT (simulés)")
    avec_capteurs = st.toggle("Utiliser les capteurs de la parcelle p1", value=True,
                              help="Sondes d'humidité à 20 et 50 cm, compteur d'eau et pluviomètre, "
                                   "simulés par iot/simulateur.py et reçus par MQTT.")
    lancer = st.button("Recalculer", width="stretch",
                       help="Le calcul se relance déjà tout seul quand un paramètre change.")

st.title("💧 Jumeau décisionnel pour l'eau")
st.caption("Plaine du Saïss (Meknès) · bilan hydrique FAO-56 · simulation Monte Carlo")

payload = {"culture": culture, "semis": str(semis), "lundi": str(lundi),
           "seuil_stress": seuil, "n_scenarios": n, "volumes": volumes,
           "parcelle": "p1" if avec_capteurs else None}
# Recalcul aussi si la réponse gardée en mémoire vient d'une ancienne version de l'API
if lancer or st.session_state.get("payload") != payload or "capteurs" not in st.session_state.get("res", {}):
    try:
        with st.spinner("Simulation des scénarios…"):
            r = requests.post(f"{API}/recommandation", json=payload, timeout=60)
    except requests.ConnectionError:
        st.error(f"L'API ne répond pas sur {API}. Lance-la avec : uvicorn api.main:app --reload")
        st.stop()
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:                        # erreur 500 : réponse en texte brut
            detail = (f"L'API a rencontré une erreur interne ({r.status_code}). "
                      "Regarde le terminal où tourne uvicorn pour le détail.")
        st.error(detail)
        st.stop()
    st.session_state.res = r.json()
    st.session_state.payload = payload

res = st.session_state.res
if "capteurs" not in res:
    st.error("L'API qui répond est une ancienne version, sans la partie capteurs. Arrête-la et relance-la : "
             "uvicorn api.main:app --reload")
    st.stop()
reco = res["recommandation"]

# ------------------------------------------------------------------ décision de la semaine
d_lundi = pd.Timestamp(res["lundi"])
titre = (f"Irriguer **{reco['volume_m3_ha']} m³/ha** cette semaine, soit environ "
         f"{reco['volume_par_jour_m3_ha']} m³/ha par jour"
         if reco["irriguer"] else "**Ne pas irriguer** cette semaine")
with st.container(border=True):
    st.markdown(f"#### Semaine du {d_lundi:%d/%m/%Y} · {NOMS[res['culture']]}, "
                f"jour {res['jour_de_saison']} sur {res['duree_saison']}")
    st.markdown(f"### {titre}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Probabilité de stress", f"{reco['p_stress'] * 100:.0f} %",
              help="Part des scénarios avec au moins un jour de stress dans la semaine")
    c2.metric("Jours de stress (moyenne)", nombre(reco["jours_stress"], 1))
    c3.metric("Marge moyenne (DH/ha)", nombre(reco["marge_moy_dh_ha"]))
    c4.metric("Marge, 5 % pires cas (DH/ha)", nombre(reco["marge_p5_dh_ha"]))
    infos = f"Déficit du sol aujourd'hui : {nombre(res['deficit_sol_mm'], 1)} mm"
    if res["capteurs"]["utilises"]:
        infos += " (recalé par les capteurs)"
    if res["besoin_estime_m3_ha"] is not None:
        infos += f" · besoin estimé pour remplir le sol : {nombre(res['besoin_estime_m3_ha'])} m³/ha"
    st.caption(infos + f" · {nombre(res['n_scenarios'])} scénarios")
    testes = ", ".join(str(int(o["volume_m3_ha"])) for o in res["options"])
    st.caption(("Volumes saisis" if payload["volumes"] else "Volumes choisis par le modèle")
               + f" (m³/ha) : {testes}")

# ------------------------------------------------------------------ onglets
syn = res["syntheses"]


def synthese(texte: str):
    st.info(f"**Synthèse.** {texte}", icon="📝")


tab_sem, tab_hist, tab_prev, tab_pol, tab_iot = st.tabs(
    ["Cette semaine", "Historique de la saison", "Prévision 4 semaines",
     "Politique d'irrigation" + (" (légumes)" if res["politique"]["legume"] else ""), "Capteurs IoT"])

# ------------------------------------------------------------------ cette semaine
with tab_sem:
    left, right = st.columns(2)

    with left:
        st.subheader("Réserve d'eau avant stress, cette semaine")
        p = res["prevision_reserve"]
        jours = pd.to_datetime(p["dates"])
        labels = [f"{JOURS[d.day_of_week]} {d:%d/%m}" for d in jours]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=labels, y=p["p90"], mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=labels, y=p["p10"], mode="lines", fill="tonexty",
                                 fillcolor="rgba(15,110,86,0.15)", line=dict(width=0),
                                 name="80 % des scénarios"))
        fig.add_trace(go.Scatter(x=labels, y=p["p50"], mode="lines+markers", line=dict(color=TEAL, width=3),
                                 name="Scénario médian"))
        fig.add_hline(y=0, line=dict(color=RED, dash="dash"), annotation_text="Seuil de stress",
                      annotation_position="bottom right")
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Réserve (mm)",
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")
        synthese(syn["semaine"])

    with right:
        st.subheader("Risque de stress selon le volume")
        o = pd.DataFrame(res["options"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=o.volume_m3_ha, y=o.p_stress * 100, mode="lines+markers",
                                 line=dict(color=PURPLE), name="P(stress)"))
        fig.add_hline(y=res["seuil_stress"] * 100, line=dict(color=RED, dash="dash"),
                      annotation_text="Risque accepté", annotation_position="top right")
        fig.add_vline(x=reco["volume_m3_ha"], line=dict(color=TEAL, width=2),
                      annotation_text="Recommandé", annotation_position="top left")
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                          xaxis_title="Volume de la semaine (m³/ha)", yaxis_title="P(stress) (%)",
                          yaxis=dict(range=[-3, 103]))
        st.plotly_chart(fig, width="stretch")
        synthese(syn["volumes"])

    st.subheader("Marge de la saison avec le volume recommandé")
    m = np.array(res["marges_dh_ha"])
    fig = go.Figure(go.Histogram(x=m, nbinsx=40, marker_color=TEAL, opacity=0.8))
    fig.add_vline(x=m.mean(), line=dict(color=PURPLE, width=2), annotation_text="Moyenne")
    fig.add_vline(x=np.percentile(m, 5), line=dict(color=RED, dash="dash"), annotation_text="5 % pires cas")
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Marge (DH/ha)",
                      yaxis_title="Nombre de scénarios", bargap=0.05)
    st.plotly_chart(fig, width="stretch")
    synthese(syn["marge"])

    with st.expander("Détail de tous les volumes testés"):
        t = o.rename(columns={"volume_m3_ha": "Volume (m³/ha)", "p_stress": "P(stress)",
                              "jours_stress": "Jours de stress", "eau_saison_m3_ha": "Eau saison (m³/ha)",
                              "rendement_relatif": "Rendement relatif", "marge_moy": "Marge moy. (DH/ha)",
                              "marge_p5": "Marge P5 (DH/ha)", "cvar5": "CVaR 5 % (DH/ha)"})
        num = st.column_config.NumberColumn
        st.dataframe(t, hide_index=True, width="stretch",
                     column_config={"P(stress)": num(format="percent"),
                                    "Jours de stress": num(format="%.2f"),
                                    "Eau saison (m³/ha)": num(format="%.0f"),
                                    "Rendement relatif": num(format="%.3f"),
                                    "Marge moy. (DH/ha)": num(format="%.0f"),
                                    "Marge P5 (DH/ha)": num(format="%.0f"),
                                    "CVaR 5 % (DH/ha)": num(format="%.0f")})

# ------------------------------------------------------------------ historique
with tab_hist:
    st.subheader("Saison depuis le semis (météo observée Open-Meteo)")
    h = pd.DataFrame(res["historique"])
    if h.empty:
        synthese(syn["historique"])
    else:
        h["dates"] = pd.to_datetime(h["dates"])
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4],
                            vertical_spacing=0.06)
        fig.add_trace(go.Scatter(x=h.dates, y=h.reserve_mm, mode="lines", line=dict(color=TEAL, width=2),
                                 name="Réserve avant stress (mm)"), row=1, col=1)
        fig.add_hline(y=0, line=dict(color=RED, dash="dash"), row=1, col=1)
        fig.add_trace(go.Bar(x=h.dates, y=h.pluie_mm, marker_color=PURPLE, name="Pluie (mm)"), row=2, col=1)
        fig.add_trace(go.Bar(x=h.dates, y=h.irrigation_m3_ha / 10, marker_color=TEAL,
                             name="Irrigation (mm, 1 mm = 10 m³/ha)"), row=2, col=1)
        fig.add_trace(go.Scatter(x=h.dates, y=h.et0_mm, mode="lines", line=dict(color=GREY, width=1),
                                 name="ET0 (mm/j)"), row=2, col=1)
        fig.update_yaxes(title_text="Réserve (mm)", row=1, col=1)
        fig.update_yaxes(title_text="mm / jour", row=2, col=1)
        fig.update_xaxes(tickformat="%d/%m")
        fig.update_layout(height=480, margin=dict(l=10, r=10, t=10, b=10), barmode="overlay",
                          legend=dict(orientation="h", y=-0.12))
        st.plotly_chart(fig, width="stretch")
        synthese(syn["historique"])
        if res["capteurs"]["jours_compteur"]:
            st.caption("Irrigations passées : volumes du compteur d'eau (simulé) les jours où il a "
                       "transmis, irrigation supposée les autres jours.")
        else:
            st.caption("Irrigations passées reconstituées : on suppose que le sol a été rempli dès que le "
                       "déficit atteignait le seuil de stress (aucun compteur d'eau pour cette période).")

        hs = h.assign(semaine=h.dates.dt.to_period("W-SUN").dt.start_time).groupby("semaine").agg(
            pluie=("pluie_mm", "sum"), et0=("et0_mm", "sum"), irrigation=("irrigation_m3_ha", "sum"),
            stress=("stress", "sum")).reset_index()
        hs["semaine"] = hs.semaine.dt.strftime("%d/%m/%Y")
        with st.expander("Historique semaine par semaine"):
            st.dataframe(hs.rename(columns={"semaine": "Semaine du", "pluie": "Pluie (mm)", "et0": "ET0 (mm)",
                                            "irrigation": "Irrigation (m³/ha)", "stress": "Jours de stress"}),
                         hide_index=True, width="stretch",
                         column_config={"Pluie (mm)": st.column_config.NumberColumn(format="%.0f"),
                                        "ET0 (mm)": st.column_config.NumberColumn(format="%.0f")})

# ------------------------------------------------------------------ prévision 4 semaines
with tab_prev:
    st.subheader("Irrigation prévue sur les 4 semaines suivantes")
    w = pd.DataFrame(res["prevision_4_semaines"])
    if w.empty:
        synthese(syn["prevision_4_semaines"])
    else:
        w["label"] = [f"S{r.semaine} · {pd.Timestamp(r.debut):%d/%m}" + (" (recommandé)" if r.fixe else "")
                      for r in w.itertuples()]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=w.label, y=w.irrigation_p50_m3_ha,
                             marker_color=[TEAL if f else "rgba(15,110,86,0.55)" for f in w.fixe],
                             error_y=dict(type="data", symmetric=False,
                                          array=w.irrigation_p90_m3_ha - w.irrigation_p50_m3_ha,
                                          arrayminus=w.irrigation_p50_m3_ha - w.irrigation_p10_m3_ha,
                                          color=GREY),
                             text=w.irrigation_p50_m3_ha, textposition="inside", insidetextanchor="start",
                             name="Irrigation médiane (m³/ha) · trait : 80 % des scénarios"))
        fig.add_trace(go.Scatter(x=w.label, y=w.p_stress * 100, mode="lines+markers",
                                 line=dict(color=RED), name="P(stress) (%)"), secondary_y=True)
        fig.update_yaxes(title_text="Irrigation (m³/ha)", secondary_y=False)
        fig.update_yaxes(title_text="P(stress) (%)", range=[0, 100], secondary_y=True, showgrid=False,
                         tickmode="array", tickvals=[0, 25, 50, 75, 100])
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
        synthese(syn["prevision_4_semaines"])
        st.caption("Semaine 1 : volume recommandé. Semaines suivantes : irrigation anticipée (remplir le sol "
                   "dès que le déficit + la consommation du jour dépasseraient le seuil de stress). "
                   "Scénarios météo : mêmes semaines des autres années (2015-2026).")
        st.dataframe(w[["semaine", "debut", "fin", "irrigation_p10_m3_ha", "irrigation_p50_m3_ha",
                        "irrigation_p90_m3_ha", "pluie_moy_mm", "etc_moy_mm", "p_stress"]].rename(columns={
            "semaine": "Semaine", "debut": "Du", "fin": "Au", "irrigation_p10_m3_ha": "Irrigation P10 (m³/ha)",
            "irrigation_p50_m3_ha": "Irrigation médiane (m³/ha)", "irrigation_p90_m3_ha": "Irrigation P90 (m³/ha)",
            "pluie_moy_mm": "Pluie moy. (mm)", "etc_moy_mm": "ETc moy. (mm)", "p_stress": "P(stress)"}),
            hide_index=True, width="stretch",
            column_config={"P(stress)": st.column_config.NumberColumn(format="percent")})

# ------------------------------------------------------------------ politique d'irrigation
with tab_pol:
    pol = pd.DataFrame(res["politique"]["stades"])
    st.subheader(f"Politique d'irrigation · {NOMS[res['culture']]}, stade par stade")
    if not res["politique"]["legume"]:
        st.caption("Politique conçue pour les légumes (tomate, oignon) ; affichée ici à titre indicatif.")
    fig = go.Figure(go.Bar(x=pol.stade, y=pol.volume_semaine_m3_ha, marker_color=TEAL,
                           text=pol.volume_semaine_m3_ha.round().astype(int), textposition="outside"))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10),
                      yaxis_title="Volume par semaine (m³/ha)")
    st.plotly_chart(fig, width="stretch")
    synthese(syn["politique"])
    t = pol.assign(periode=[f"{pd.Timestamp(r.debut):%d/%m} → {pd.Timestamp(r.fin):%d/%m}"
                            for r in pol.itertuples()])
    st.dataframe(t[["stade", "periode", "jours", "kc", "racines_m", "etc_mm_j", "seuil_deficit_mm",
                    "dose_m3_ha", "intervalle_j", "volume_semaine_m3_ha", "volume_stade_m3_ha"]].rename(columns={
        "stade": "Stade", "periode": "Période", "jours": "Jours", "kc": "Kc", "racines_m": "Racines (m)",
        "etc_mm_j": "ETc (mm/j)", "seuil_deficit_mm": "Irriguer quand le déficit atteint (mm)",
        "dose_m3_ha": "Dose par apport (m³/ha)", "intervalle_j": "Un apport tous les (j)",
        "volume_semaine_m3_ha": "Volume par semaine (m³/ha)", "volume_stade_m3_ha": "Volume du stade (m³/ha)"}),
        hide_index=True, width="stretch")
    st.caption("Valeurs médianes sur 300 saisons tirées de la météo réelle des autres années, "
               "pour cette date de semis. Le déficit du sol se suit avec le bilan hydrique ou une sonde.")

# ------------------------------------------------------------------ capteurs IoT
@st.fragment(run_every="10s")
def etat_capteurs(parcelle: str):
    """État des capteurs, rafraîchi toutes les 10 s sans relancer la simulation."""
    try:
        r = requests.get(f"{API}/capteurs/{parcelle}", timeout=10)
        r.raise_for_status()
        liste = r.json()["capteurs"]
    except (requests.RequestException, ValueError, KeyError):
        st.caption("État des capteurs indisponible (API injoignable ou ancienne version).")
        return
    if not liste:
        st.caption("Aucune mesure reçue pour cette parcelle.")
        return
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    noms = {"station_vent": "Vent (2 m)", "station_hr": "Humidité de l'air", "compteur": "Compteur d'eau",
            "pluvio": "Pluviomètre"}

    def rang(c):
        n = c["capteur"]
        if n.startswith("sol_"):
            return (0, int(n[4:-2]))
        return (1, list(noms).index(n) if n in noms else 9)

    liste = sorted(liste, key=rang)
    sol = [c for c in liste if c["capteur"].startswith("sol_")]
    autres = [c for c in liste if not c["capteur"].startswith("sol_")]
    if sol:
        st.markdown("**Humidité du sol, une sonde tous les 20 cm**")
        _cartes(sol, now, lambda n: f"Sonde à {n[4:-2]} cm")
    if autres:
        st.markdown("**Station météo, compteur et pluviomètre**")
        _cartes(autres, now, lambda n: noms.get(n, n))


def _cartes(liste, now, nom, par_ligne: int = 4):
    for i in range(0, len(liste), par_ligne):
        cols = st.columns(par_ligne)
        for col, c in zip(cols, liste[i:i + par_ligne]):
            _carte(col, c, now, nom)


def _carte(col, c, now, nom):
    """Une carte : dernière valeur du capteur, en ligne ou non, ancienneté de la mesure."""
    t = datetime.fromisoformat(c["time_utc"].rstrip("Z"))
    age = now - t
    if age < timedelta(minutes=2):
        depuis = f"il y a {max(int(age.total_seconds()), 0)} s"
    elif age < timedelta(hours=2):
        depuis = f"il y a {int(age.total_seconds() // 60)} min"
    elif age < timedelta(days=2):
        depuis = f"il y a {int(age.total_seconds() // 3600)} h"
    else:
        depuis = f"le {t:%d/%m/%Y}"
    valeur = (f"{nombre(c['valeur'], 3)} m³/m³" if c["unite"] == "m3/m3"
              else f"{nombre(c['valeur'], 1)} {c['unite'].replace('m3', 'm³')}")
    col.metric(("🟢 " if c["en_ligne"] else "⚪ ") + nom(c["capteur"]), valeur,
               help=f"{c['capteur']} · dernière mesure {depuis}")
    col.caption(f"{'en ligne' if c['en_ligne'] else 'hors ligne'} · {depuis}")


with tab_iot:
    cap = res["capteurs"]
    st.subheader("Capteurs de la parcelle p1 (simulés), en direct")
    etat_capteurs("p1")
    st.caption("🟢 en ligne : mesure reçue depuis moins de 3 h (sondes, station météo) ou 26 h (compteur et pluviomètre, un message par jour). Pour des capteurs en ligne, lance le simulateur "
               "en temps réel : `python -m iot.simulateur --temps-reel --intervalle 10` (blé dur de la saison "
               "en cours). Les mesures du jour servent à la recommandation du lundi suivant.")
    st.subheader("Ce que les capteurs corrigent dans le jumeau")
    if not cap["utilises"]:
        if not payload["parcelle"]:
            st.info("Active « Utiliser les capteurs de la parcelle p1 » dans la barre latérale.", icon="📡")
        else:
            st.info("Aucune mesure de capteur pour cette saison. Génère-les avec le simulateur, puis clique "
                    "sur Recalculer :", icon="📡")
            if pd.Timestamp(res["lundi"]).date() >= _lundi_courant:
                st.code(f"python -m iot.simulateur --temps-reel --culture {res['culture']} "
                        f"--semis {res['semis']} --intervalle 10", language="powershell")
            else:
                st.code(f"python -m iot.simulateur --culture {res['culture']} --semis {res['semis']} "
                        f"--fin {res['lundi']} --direct", language="powershell")
    else:
        cmp_ = cap["comparaison"]
        c0, c1, c2 = st.columns(3)
        c0.metric("Jours avec sondes d'humidité", cap["jours_humidite"])
        c1.metric("Jours avec compteur d'eau", cap["jours_compteur"])
        c2.metric("Jours avec station météo (ET0 mesurée)", cap.get("jours_station", 0))
        c3, c4 = st.columns(2)
        if cmp_ and cmp_["ecart_moyen_sans_capteur_mm"] is not None:
            c3.metric("Écart aux sondes, modèle seul", f"{nombre(cmp_['ecart_moyen_sans_capteur_mm'], 1)} mm")
            c4.metric("Écart aux sondes, jumeau recalé", f"{nombre(cmp_['ecart_moyen_jumeau_mm'], 1)} mm",
                      delta=f"{nombre(cmp_['ecart_moyen_jumeau_mm'] - cmp_['ecart_moyen_sans_capteur_mm'], 1)} mm",
                      delta_color="inverse")
        if cmp_:
            c = pd.DataFrame(cmp_)
            c["dates"] = pd.to_datetime(c["dates"])
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38],
                                vertical_spacing=0.07,
                                subplot_titles=("Déficit du sol Dr (plus haut = sol plus sec)",
                                                "Irrigation cumulée depuis le semis"))
            fig.add_trace(go.Scatter(x=c.dates, y=c.seuil_stress_mm, mode="lines",
                                     line=dict(color=RED, dash="dash", width=1.5),
                                     name="Seuil de stress (RAW)"), row=1, col=1)
            fig.add_trace(go.Scatter(x=c.dates, y=c.dr_sans_capteur_mm, mode="lines",
                                     line=dict(color=GREY, width=2, dash="dot"),
                                     name="Modèle seul (sans capteur)"), row=1, col=1)
            fig.add_trace(go.Scatter(x=c.dates, y=c.dr_mesure_mm, mode="markers",
                                     marker=dict(color=PURPLE, size=6, opacity=0.7),
                                     name="Mesure des sondes"), row=1, col=1)
            fig.add_trace(go.Scatter(x=c.dates, y=c.dr_jumeau_mm, mode="lines",
                                     line=dict(color=TEAL, width=3), name="Jumeau recalé"), row=1, col=1)
            fig.add_trace(go.Scatter(x=c.dates, y=c.irrigation_cumul_supposee_m3_ha, mode="lines",
                                     line=dict(color=GREY, width=2, dash="dot", shape="hv"),
                                     name="Irrigation supposée"), row=2, col=1)
            fig.add_trace(go.Scatter(x=c.dates, y=c.irrigation_cumul_jumeau_m3_ha, mode="lines",
                                     line=dict(color=TEAL, width=3, shape="hv"),
                                     name="Irrigation mesurée (compteur)"), row=2, col=1)
            fig.update_yaxes(title_text="Dr (mm)", row=1, col=1)
            fig.update_yaxes(title_text="m³/ha", row=2, col=1)
            fig.update_xaxes(tickformat="%d/%m")
            fig.update_layout(height=600, margin=dict(l=10, r=10, t=30, b=10),
                              legend=dict(orientation="h", y=-0.1))
            st.plotly_chart(fig, width="stretch")

            if cap.get("jours_station") and "et0_jumeau_mm" in cmp_:
                fe = go.Figure()
                fe.add_trace(go.Scatter(x=c.dates, y=c.et0_open_meteo_mm, mode="lines",
                                        line=dict(color=GREY, width=2, dash="dot"), name="ET0 Open-Meteo"))
                fe.add_trace(go.Scatter(x=c.dates, y=c.et0_jumeau_mm, mode="lines",
                                        line=dict(color=TEAL, width=3), name="ET0 de la parcelle (station)"))
                fe.update_yaxes(title_text="mm/j")
                fe.update_xaxes(tickformat="%d/%m")
                fe.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10),
                                 title="Évapotranspiration de référence : vent et humidité mesurés sur la parcelle",
                                 legend=dict(orientation="h", y=-0.2))
                st.plotly_chart(fe, width="stretch")
                tot_om, tot_st = c.et0_open_meteo_mm.sum(), c.et0_jumeau_mm.sum()
                synthese(f"Avec le vent et l'humidité de la station, l'ET0 de la saison passe de "
                         f"{nombre(tot_om)} mm (Open-Meteo) à {nombre(tot_st)} mm "
                         f"({'+' if tot_st >= tot_om else ''}{nombre(100 * (tot_st / tot_om - 1))} %).")

            d = cap["dernier_recalage"]
            texte = ""
            if d:
                texte = (f"La veille du lundi ({pd.Timestamp(d['date']):%d/%m}), le modèle seul estimait un déficit "
                         f"de {nombre(c.dr_sans_capteur_mm.iloc[-1], 1)} mm ; les sondes mesuraient "
                         f"{nombre(d['dr_mesure_mm'], 1)} mm. Le jumeau retient {nombre(d['dr_retenu_mm'], 1)} mm "
                         f"(80 % mesure, 20 % modèle) et c'est ce déficit qui fixe la recommandation. ")
            texte += (f"Sur la saison, le compteur a enregistré "
                      f"{nombre(c.irrigation_cumul_jumeau_m3_ha.iloc[-1])} m³/ha, contre "
                      f"{nombre(c.irrigation_cumul_supposee_m3_ha.iloc[-1])} m³/ha supposés sans capteur.")
            synthese(texte)
        st.caption("Capteurs simulés (iot/simulateur.py) : la parcelle simulée consomme 15 % de plus que le "
                   "modèle (air plus sec et plus venté, mesuré par la station) et l'agriculteur irrigue à dose fixe tous les 5 jours. Les mesures passent par MQTT "
                   "comme celles de vrais capteurs. Ce ne sont pas des mesures de terrain.")

st.warning(res["avertissement"], icon="⚠️")
