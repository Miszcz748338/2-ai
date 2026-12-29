import os
import time
from typing import Callable

import requests
import streamlit as st

st.set_page_config(page_title="Dwa AI – wspólna odpowiedź", page_icon="🤝", layout="centered")

GEMINI_MODEL = "gemini-2.5-flash"
OPENROUTER_MODEL = "openrouter/free"


def call_with_retry(fn: Callable[[], str], retries: int = 3, base_delay: float = 2.0) -> str:
    last_error = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            last_error = exc
            if attempt < retries - 1:
                time.sleep(base_delay * (2 ** attempt))
    raise RuntimeError(f"Nie udało się uzyskać odpowiedzi po {retries} próbach: {last_error}")


def call_gemini(prompt: str, api_key: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    response = requests.post(
        url,
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=90,
    )
    if not response.ok:
        raise RuntimeError(f"Gemini ({response.status_code}): {response.text[:700]}")
    data = response.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError, TypeError):
        raise RuntimeError(f"Gemini zwróciło nieoczekiwany format: {data}")


def call_openrouter(prompt: str, api_key: str) -> str:
    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://streamlit.app",
            "X-Title": "Dwa AI – wspólna odpowiedź",
        },
        json={
            "model": OPENROUTER_MODEL,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=90,
    )
    if not response.ok:
        raise RuntimeError(f"OpenRouter ({response.status_code}): {response.text[:700]}")
    data = response.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError):
        raise RuntimeError(f"OpenRouter zwrócił nieoczekiwany format: {data}")


def collaborative_answer(prompt: str, gemini_key: str, openrouter_key: str) -> dict[str, str]:
    draft = call_with_retry(lambda: call_gemini(
        "Odpowiedz na pytanie użytkownika jasno, rzetelnie i po polsku.\n\nPytanie:\n" + prompt,
        gemini_key,
    ))
    critique = call_with_retry(lambda: call_openrouter(
        "Jesteś niezależnym recenzentem odpowiedzi AI. Sprawdź poprawność, kompletność i jasność. "
        "Wskaż konkretne błędy lub braki. Jeśli odpowiedź jest dobra, zacznij od słowa OK.\n\n"
        f"PYTANIE:\n{prompt}\n\nODPOWIEDŹ DO OCENY:\n{draft}",
        openrouter_key,
    ))
    if critique.strip().upper().startswith("OK"):
        final_answer = draft
    else:
        final_answer = call_with_retry(lambda: call_gemini(
            "Popraw swoją wcześniejszą odpowiedź, uwzględniając konstruktywną recenzję. "
            "Nie dopisuj informacji, których nie jesteś pewien. Odpowiedz po polsku.\n\n"
            f"PYTANIE:\n{prompt}\n\nPIERWOTNA ODPOWIEDŹ:\n{draft}\n\nRECENZJA:\n{critique}",
            gemini_key,
        ))
    return {"draft": draft, "critique": critique, "final": final_answer}


st.title("🤝 Dwa AI – wspólna odpowiedź")
st.write("Gemini przygotowuje odpowiedź, drugi model AI ją sprawdza, a Gemini w razie potrzeby poprawia.")

with st.expander("🔑 Klucze API – wklej tylko w tej sesji", expanded=True):
    gemini_key = st.text_input("Klucz Gemini API", type="password", help="Pobierzesz go w Google AI Studio.")
    openrouter_key = st.text_input("Klucz OpenRouter", type="password", help="OpenRouter może udostępniać modele z darmowym limitem.")
    st.caption("Nie wpisuj kluczy w publicznym repozytorium ani nie udostępniaj ich nikomu. Ta wersja przesyła je z aplikacji do dostawców API.")

question = st.text_area(
    "Co mają wspólnie opracować?",
    placeholder="Np. Wyjaśnij różnicę między procesem a wątkiem w 5 punktach.",
    height=130,
)

if st.button("Uruchom współpracę AI", type="primary", use_container_width=True):
    if not gemini_key or not openrouter_key:
        st.error("Wklej oba klucze API.")
    elif not question.strip():
        st.error("Wpisz pytanie.")
    else:
        with st.spinner("Modele rozmawiają i sprawdzają odpowiedź. To może chwilę potrwać…"):
            try:
                result = collaborative_answer(question.strip(), gemini_key.strip(), openrouter_key.strip())
                st.success("Gotowe – modele zakończyły współpracę.")
                st.subheader("✅ Odpowiedź końcowa")
                st.markdown(result["final"])
                with st.expander("1. Pierwsza odpowiedź Gemini"):
                    st.markdown(result["draft"])
                with st.expander("2. Recenzja drugiego modelu"):
                    st.markdown(result["critique"])
            except Exception as exc:
                st.error(str(exc))
                st.info("Sprawdź klucze, dostępność darmowego limitu i nazwę dostępnego modelu. Jeśli limit darmowy jest wyczerpany, dostawca może wymagać płatności.")

st.divider()
st.caption("To nie jest oficjalne połączenie z ChatGPT. OpenRouter wybiera model dostępny w swoim katalogu; nie gwarantuje stałej dostępności darmowego modelu.")
