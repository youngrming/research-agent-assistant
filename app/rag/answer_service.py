import os

from openai import OpenAI

from app.rag.search_service import SearchService


class AnswerService:
    """基于检索结果生成带有来源引用的回答。"""

    def __init__(self):
        api_key = os.getenv("DEEPSEEK_API_KEY")

        if not api_key:
            raise ValueError("未设置 DEEPSEEK_API_KEY")

        self.search_service = SearchService()

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
            timeout=60.0,
            max_retries=0,
        )

    def ask(self, question: str, top_k: int = 5) -> dict:
        if not question.strip():
            raise ValueError("问题不能为空")

        if not 1 <= top_k <= 20:
            raise ValueError("top_k 必须在 1 到 20 之间")

        # 第一步：检索论文
        retrieval = self.search_service.search(
            question,
            top_k,
        )

        chunks = retrieval["results"]

        if not chunks:
            return {
                "question": question,
                "strategy": retrieval["strategy"],
                "answer": "知识库中没有检索到相关内容。",
                "sources": [],
            }

        # 第二步：构造带编号的参考资料
        context_parts = []
        sources = []

        for index, chunk in enumerate(chunks, start=1):
            context_parts.append(
                f"[{index}]\n"
                f"文件：{chunk['source']}\n"
                f"页码：{chunk['page']}\n"
                f"内容：{chunk['text']}"
            )

            sources.append({
                "ref": index,
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
            })

        context = "\n\n".join(context_parts)

        # 第三步：让 DeepSeek 根据论文回答
        response = self.client.chat.completions.create(
            model="deepseek-flash",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是一名严谨的科研论文问答助手。"
                        "只能依据用户提供的论文片段回答问题。"
                        "不要编造实验数据或论文结论。"
                        "关键结论后使用 [1]、[2] 等编号引用来源。"
                        "如果资料不足，请明确说明无法确定。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"问题：\n{question}\n\n"
                        f"参考论文片段：\n{context}"
                    ),
                },
            ],
            max_tokens=600,
            extra_body={
                "thinking": {"type": "disabled"}
            },
        )

        answer = response.choices[0].message.content

        return {
            "question": question,
            "strategy": retrieval["strategy"],
            "answer": answer,
            "sources": sources,
        }