import os
os.environ["PYTHONIOENCODING"] = "utf-8"
from src.rag_service.infrastructure.prompt_templates import get_prompt, detect_template_from_question

query = "What is GST?"
template_id, params = detect_template_from_question(query)
print(f"Detected Template: {template_id}")

params.update({"retrieved_context": "GST (Goods and Services Tax) is an indirect tax used in India on the supply of goods and services.", "user_query": query})
prompt = get_prompt(template_id, **params)
with open("tmp_prompt_output.txt", "w", encoding="utf-8") as f:
    f.write(prompt)
print("Prompt saved to tmp_prompt_output.txt")
