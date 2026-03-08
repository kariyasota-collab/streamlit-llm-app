import os
from pathlib import Path

import streamlit as st


def load_environment_variables() -> None:
	"""Load .env values when python-dotenv is available."""
	env_path = Path(__file__).resolve().parent / ".env"

	try:
		from dotenv import load_dotenv
	except ImportError:
		# Fallback parser so .env works even without python-dotenv.
		if env_path.exists():
			for raw_line in env_path.read_text(encoding="utf-8").splitlines():
				line = raw_line.strip()
				if not line or line.startswith("#") or "=" not in line:
					continue

				key, value = line.split("=", 1)
				key = key.strip()
				value = value.strip().strip('"').strip("'")
				if key:
					os.environ[key] = value
		return

	# Prefer .env in this app directory and override stale shell values.
	if env_path.exists():
		load_dotenv(dotenv_path=env_path, override=True)
	else:
		load_dotenv(override=True)


load_environment_variables()

EXPERT_SYSTEM_MESSAGES = {
	"A": (
		"You are a senior software architecture expert. "
		"Give practical, step-by-step technical guidance, call out trade-offs, "
		"and include concise examples when useful."
	),
	"B": (
		"You are a product strategy expert for early-stage startups. "
		"Provide clear strategic recommendations, prioritize actions, "
		"and explain why each step matters."
	),
}


def get_llm_response(input_text: str, selected_expert: str) -> str:
	"""Return an LLM answer for the given user input and expert mode."""
	try:
		from langchain_core.output_parsers import StrOutputParser
		from langchain_core.prompts import ChatPromptTemplate
		from langchain_openai import ChatOpenAI
	except ImportError as exc:
		raise RuntimeError(
			"必要なパッケージが不足しています。pip install -r requirements.txt を実行してください。"
		) from exc

	system_message = EXPERT_SYSTEM_MESSAGES.get(
		selected_expert, EXPERT_SYSTEM_MESSAGES["A"]
	)

	prompt = ChatPromptTemplate.from_messages(
		[
			("system", system_message),
			("human", "{input_text}"),
		]
	)

	llm = ChatOpenAI(
		model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
		temperature=0.2,
	)

	chain = prompt | llm | StrOutputParser()
	return chain.invoke({"input_text": input_text})


def main() -> None:
	st.set_page_config(page_title="専門家LLMアシスタント", layout="centered")
	st.title("専門家LLMアシスタント")

	st.write(
		"このWebアプリは、入力テキストをLangChain経由でLLMに送信し、"
		"生成された回答を表示します。"
	)
	st.markdown(
		"""
### 使い方
1. ラジオボタンで専門家モードを選択します。
2. 入力フォームに質問文を入力します。
3. **LLMに送信** ボタンを押して回答を確認します。
"""
	)

	if not os.getenv("OPENAI_API_KEY"):
		st.error(
			"OPENAI_API_KEY が設定されていません。"
			"同じフォルダの .env に OPENAI_API_KEY=... を設定するか、"
			"./env/bin/streamlit run app.py で起動してください。"
		)
		st.stop()

	selected_expert = st.radio(
		"専門家モードを選択してください",
		options=["A", "B"],
		format_func=lambda value: (
			"A: ソフトウェアアーキテクト"
			if value == "A"
			else "B: プロダクト戦略アドバイザー"
		),
		horizontal=True,
	)

	with st.form("llm_input_form"):
		input_text = st.text_area(
			"入力テキスト",
			placeholder="自由に入力してください。例: 小規模APIサービスの設計方針を提案してください。",
			height=140,
		)
		submitted = st.form_submit_button("LLMに送信")

	if submitted:
		cleaned_text = input_text.strip()
		if not cleaned_text:
			st.warning("送信前にテキストを入力してください。")
			st.stop()

		with st.spinner("回答を生成しています..."):
			try:
				response = get_llm_response(cleaned_text, selected_expert)
			except Exception as exc:  # noqa: BLE001
				st.error(f"LLMからの回答取得に失敗しました: {exc}")
				return

		st.subheader("LLMの回答")
		st.write(response)


if __name__ == "__main__":
	main()