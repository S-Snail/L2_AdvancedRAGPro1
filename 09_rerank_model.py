"""
    4、Post-Retrieval后检索优化

    与检索前处理相对应，这是在`完成检索后`对检索出的相关知识块做必要补充处理的阶段。

    比如：
        对检索的结果借助更专业的排序模型与算法进行`重排序` 或者 `过滤`掉一些不符合条件的知识块等，使得最需要、最合规的知识块处于上
    下文的最前端，这有助于提高大模型的输出质量。


    4.1、重排序 --- 使用模型进行重排序

"""
from langchain_core.documents import Document
from sqlalchemy.testing.suite.test_reflection import metadata

from models import get_ali_rerank

# 初始化阿里重排序模型
reranker = get_ali_rerank()
# 示例1：直接对字符串进行重排序
query = "孕妇感冒了怎么办"
# 待排序的文档列表（字符串格式）
documents = [
    "感冒应该吃999感冒灵",
    "高血压患者感冒了吃什么",
    "感冒了可以吃感康，但是孕妇禁用"
]
# 使用重排序模型计算文档与查询的相关性得分
# 返回：每个文档的得分列表（数值越高表示相关性越强）
# rerank --- 一种处理模式，特点：轻量级快速评分
scores = reranker.rerank(documents, query)
print("示例1：重排序得分：\n", scores)

print("-" * 100)

# 示例2：处理包含元数据的Document对象
documents = [
    Document(
        page_content="感冒应该吃999感冒灵",
        metadata={"source": "999感冒灵"}
    ),
    Document(
        page_content="高血压患者感冒了吃什么",
        metadata={"source": "高血压患者"}
    ),
    Document(
        page_content="感冒了可以吃感康，但是孕妇禁用",
        metadata={"source": "感康"}
    )
]
# 返回：按相关性将序排列的心文档列表
# 输出：按相关性排序的新文档列表 特点：保留原始文档结构和元数据
scores = reranker.compress_documents(documents=documents, query=query)
print("示例2：重排序得分：\n", scores)
