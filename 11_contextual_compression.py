"""
   # 4、Post-Retrieval后检索-上下文压缩 和 过滤

    上下文压缩和过滤-痛点分析：

        我们划分文档块的时候，通常不知道用户的查询，这意味着，与查询最相关的信息可能隐藏在一个包含大量不相关文本的文档中，这样输入给LLM，可
    能会导致更昂贵的LLM调用和较差的响应。

    上下文压缩和过滤-基本思路：

        使用给定查询的上下文来压缩它们，以便只返回相关信息，而不是立即按原样返回检索到的文档。
    见：contextual_compression.png

   目的是在检索文档后，对检索到的文档进行压缩，以减少无关信息，提高查询结果的相关性和质量
"""
from langchain_chroma import Chroma
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor, LLMChainFilter, EmbeddingsFilter, \
    DocumentCompressorPipeline
from langchain_community.document_loaders import TextLoader
from langchain_community.document_transformers import EmbeddingsRedundantFilter
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter

from models import get_ali_clients, get_ali_rerank

"""
    1. 加载文档
    2. 存储 --- 向量化存储
    3. 检索 --- 根据用户的问题进行相似度检索
    4. 把文档传递给大模型 进行回答
"""

# 获得访问大模型和嵌入模型客户端
llm, embeddings_model = get_ali_clients()


# 格式化输出
def pretty_print_docs(docs):
    print(f"\n{'-'}*100".join(
        [f"Document {i + 1}:\n\n" + d.page_content for i, d in enumerate(docs)]
    ))


documents = TextLoader("./deepseek百度百科.txt", encoding="utf-8").load()
text_spliter = RecursiveCharacterTextSplitter(
    chunk_overlap=100,
    chunk_size=1024
)
texts = text_spliter.split_documents(documents)

# 使用基础检索器
retriever = Chroma.from_documents(texts, embeddings_model).as_retriever()

# docs = retriever.invoke("deepseek的发展历程")
# print("------------------------------ 压缩前 ---------------------------")
# pretty_print_docs(docs)

"""
    LLMChainExtractor压缩 ( LLM Chain Extractor --- LLM链提取器)
    利用大语言模型（LLM）从检索到的文档中提取与查询相关的信息
    它会将文档内容输入到LLM中，让LLM分析并提取出最相关的部分，从而实现文档的压缩
    需要调用大语言模型，计算成本较高，并且处理速度相对较慢
"""
print("-------------------------- 第一种：LLMChainExtractor压缩 -------------------------------")
# 使用上下文压缩检索器
"""
代码解读：
这段代码先按问题检索出若干篇文档，再让大模型逐篇摘出与问题有关的原文。摘不到的整篇丢弃，摘得到的用摘录替换原来的正文,原来的 metadata 保留。
compression_retriever.invoke("deepseek的发展历程") 实际做两步：
    - base_retriever 用这个问题到 Chroma 里做相似度检索。这里创建检索器时没有设置 k，默认取最相似的 4 篇。
    - compressor 对这 4 篇逐篇调用大模型。每篇单独一次调用，输入是问题和该篇的 page_content。
    默认提示词要求模型只摘抄原文里能用来回答问题的部分，不要改写。如果整篇都无关，模型必须只返回 NO_OUTPUT。
    
    返回值这样处理：
        - 结果是 NO_OUTPUT 或空字符串：这篇被丢掉。
        - 有摘录：新建一篇 Document，正文换成摘录，原来的 metadata 保留。
"""
compressor = LLMChainExtractor.from_llm(llm)
# ContextualCompressionRetriever -- 创建文档压缩器
compression_retriever = ContextualCompressionRetriever(
    base_retriever=retriever,
    base_compressor=compressor
)
compressed_docs = compression_retriever.invoke("deepseek的发展历程")
pretty_print_docs(compressed_docs)

"""
    LLMChainFilter 同样基于大语言模型
    工作方式：
    对检索到的文档进行过滤，只保留与查询相关的文档。
    它会让LLM判断每个文档是否与查询相关，如果相关则保留，否则过滤掉。
    相对 LLMChainExtractor来说，计算成本可能稍微低一些，因为它只进行简单的过滤操作。同时，也能有效地筛选出相关文档。
    仍然依赖于大语言模型调用，计算成本和处理速度仍然是需要考虑的因素。
"""
print("----------------------------- 第二种：LLMChainFilter压缩后 ------------------------------------")
"""
代码解读：
这里的「压缩」是整篇取舍：检索出的文档原文保持不变，大模型只判断每一篇与问题是否相关，不相关的直接丢掉。

invoke("deepseek的发展历程") 仍然先走 base_retriever，默认取出最相似的 4 篇。
随后 LLMChainFilter 把这 4 篇一次性交给模型判断，每篇一次调用。提示词只要求回答 YES 或 NO：
    - YES 保留原来的 Document，正文和元数据都不改；
    - NO 则从结果中移除。
"""
# LLMChainFilter 是稍微简单但更强大的压缩器
_filter = LLMChainFilter.from_llm(llm)
compression_retriever = ContextualCompressionRetriever(
    base_retriever=retriever,
    base_compressor=_filter
)
compressed_docs = compression_retriever.invoke("deepseek的发展历程")
pretty_print_docs(compressed_docs)

"""
    EmbeddingsFilter
    通过计算文档和查询的嵌入向量之间的相似度，返回与查询相似度超过设定阈值的文档
    本质上就是利用嵌入模型将文档和查询转换为向量表示，然后使用余弦相似度方法来衡量它们之间的相似性。
    计算成本低了，处理速度较快，因为它主要是基于向量计算，而不需要调用大语言模型。
    相似度的判断可能不够准确，因为它只基于嵌入向量的相似度，而没有考虑语义的深层次理解。
"""
print("----------------------------- 第三种：EmbeddingsFilter压缩后 --------------------------")
# 对每个检索到的文档进行额外的LLM调用既昂贵又缓慢
# EmbeddingsFilter 通过嵌入文档和查询并仅返回那些与查询足够相似嵌入的文档来提供更便宜且更快的选项
embeddings_filter = EmbeddingsFilter(
    embeddings=embeddings_model, similarity_threshold=0.6
)
compression_retriever = ContextualCompressionRetriever(
    base_retriever=retriever,
    base_compressor=embeddings_filter
)
compressed_docs = compression_retriever.invoke(
    "deepseek的发展历程"
)
pretty_print_docs(compressed_docs)

"""
    首先TextSpliter可以用作文档转换器，将文档分割成更小的块，
    然后EmbeddingsRedundantFilter 根据文档之间嵌入的相似性来过滤掉冗余文档，
    该过滤操作以文本的嵌入向量为依据，也就是借助余弦相似度来衡量文本之间的相似程度，
    进而判定是否存在冗余，它会把文本列表转化成对应的嵌入向量，然后计算每对文本之间的余弦相似度。
    一旦相似度超出设定的阈值，就会将其中一个文本判定为冗余并过滤掉。
    最后，EmbeddingFilter 根据与查询的相关性进行过滤
"""
print("------------------------------ 第四种：组合压缩后 -----------------------------------")
"""
代码解读：
    EmbeddingsRedundantFilter 的默认阈值是 0.95：两篇文档的余弦相似度大于 0.95，才认为内容重复，并丢掉其中一篇。
    它只比较文档和文档，不拿文档去和用户问题比。所有文档先各自嵌入成向量，再算一张两两相似度矩阵。假设切分后有 N 篇，矩阵有 N×N 个分数；
    对角线上是自己和自己，不算冗余。真正用来判断的是上三角或下三角里的那一半，也就是 N×(N-1)/2 对。
    相似度超过 0.95 的一对，会删掉其中一篇。删的时候按相似度从高到低处理；如果某篇已经因为另一对比较被删掉，就跳过。
    所以留下几篇取决于这批评论文本有多像，代码里没有写死条数。
    
    管道后面还有 relevant_filter，它再用 0.6 的阈值，把每篇文档和问题「deepseek的发展历程」比较，丢掉不够相关的。
    最终篇数是「检索结果经分块、去重、再按问题过滤」之后剩下的数量，同一次运行之前无法确定。
    
"""
# DocumentCompressorPipeline轻松的按顺序组合多个压缩器
# 创建字符文本分割器，设置每个块的大小为300个字符，块之间无重叠，分隔符为句号和空格
spliter = CharacterTextSplitter(chunk_size=300, chunk_overlap=0, separator=". ")
# 创建基于嵌入的冗余过滤器，使用之前获取的嵌入模型
redundant_filter = EmbeddingsRedundantFilter(embeddings=embeddings_model)  # 去重，冗余
# 创建基于嵌入的相关性过滤器，使用之前获取的嵌入模型，设置相似度阈值为0.6
relevant_filter = EmbeddingsFilter(embeddings=embeddings_model, similarity_threshold=0.6)
# 创建文档压缩管道：先分割文档，然后过滤冗余文档，最后根据查询相关性过滤文档。
pipeline_compressor = DocumentCompressorPipeline(
    transformers=[spliter, redundant_filter, relevant_filter]
)
# 创建上下文压缩检索器
reranker = get_ali_rerank(top_n=5)
compression_retriever = ContextualCompressionRetriever(
    base_retriever=retriever,
    base_compressor=pipeline_compressor
)
# 执行查询并获取压缩后的文档
compressed_docs = compression_retriever.invoke("deepseek的发展历程")
pretty_print_docs(compressed_docs)
