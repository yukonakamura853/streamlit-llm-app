# app.py
# -*- coding: utf-8 -*-
"""
Streamlit × LangChain のシンプルな LLM アプリ
- 入力フォームは1つ
- ラジオで専門家ロール（A/B）を選択し、システムメッセージを切替
- OpenAI APIキーは .env →（あれば）Streamlit Secrets の順で読み込み
"""
import os
import streamlit as st
from dotenv import load_dotenv

# LangChain
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# --- 環境変数の読み込み（ローカル: .env / 本番: Secrets） ---
load_dotenv()  # .env を読む（ローカル用）

def resolve_openai_api_key() -> str | None:
    """
    .env/OS の OPENAI_API_KEY を優先し、次に Streamlit Secrets を上書きで採用。
    ローカルで secrets.toml が無い場合は st.secrets 参照時に例外が出るため、try/except で握りつぶす。
    """
    key = os.getenv("OPENAI_API_KEY")
    try:
        # Cloud やローカルで .streamlit/secrets.toml がある場合はこちらが優先
        key = st.secrets.get("OPENAI_API_KEY", key)  # type: ignore[attr-defined]
    except Exception:
        # ローカルで secrets が無いときはここに来る（問題なし）
        pass

    if key:
        os.environ["OPENAI_API_KEY"] = key  # LangChain / openai パッケージ用に反映
    return key

OPENAI_API_KEY = resolve_openai_api_key()


# --- Streamlit ページ設定 ---
st.set_page_config(page_title="LLMアプリ（Streamlit × LangChain）", page_icon="🦜", layout="centered")
st.title("Streamlit × LangChain で LLM アプリ")
with st.expander("アプリの概要 / 使い方", expanded=True):
    st.markdown(
        "- ラジオで **専門家ロール** を選ぶ → テキストを入力 → **送信**。\n"
        "- ローカルは `.env` の `OPENAI_API_KEY` を参照。デプロイ時は **App settings → Secrets** に設定。\n"
        "- すべてのファイルは **UTF-8** で保存してください。"
    )

# --- 専門家ロール（システムメッセージ） ---
ROLES = {
    "クラウドセキュリティ専門家（A）": (
        "あなたはクラウドセキュリティの専門家です。"
        "リスク評価、最小権限、ネットワーク分離、ゼロトラスト、監査・可観測性、"
        "コンプライアンスを踏まえ、実務的に日本語で簡潔に提案してください。"
    ),
    "Pythonエンジニア（B）": (
        "あなたはシニアPythonエンジニアです。"
        "ベストプラクティス、計算量、可読性、テスト容易性に配慮し、"
        "必要なら簡潔なコード例も含めて日本語で説明してください。"
    ),
}

# --- LLM 呼び出し関数（要件：入力テキスト＆ラジオ選択→回答を返す） ---
def run_llm(user_text: str, role_key: str) -> str:
    """選択した専門家ロールで user_text に回答を生成して返す。"""
    system_msg = ROLES.get(role_key, "あなたは有能なアシスタントです。日本語で回答してください。")

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_msg),
            ("human", "{input}"),
        ]
    )

    # 必要に応じてモデル名を変更可（例: "gpt-4o" / "gpt-4o-mini" など）
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"input": user_text})


# --- UI（入力フォーム1つ＋ラジオ） ---
with st.form("main_form", clear_on_submit=False):
    role = st.radio("専門家の種類を選択してください", list(ROLES.keys()), horizontal=True)
    user_text = st.text_area("入力テキスト", height=160, placeholder="例：AWSでゼロトラストを進める手順は？")
    submitted = st.form_submit_button("送信")

# --- 実行 ---
if submitted:
    if not user_text.strip():
        st.warning("テキストを入力してください。")
    elif not os.getenv("OPENAI_API_KEY"):
        st.error("OpenAI APIキーが見つかりません。ローカルは .env、本番は Secrets に設定してください。")
    else:
        with st.spinner("LLM に問い合わせ中..."):
            try:
                answer = run_llm(user_text, role)
                st.subheader("回答")
                st.write(answer)
            except Exception as e:
                st.error(f"エラーが発生しました: {e}")
