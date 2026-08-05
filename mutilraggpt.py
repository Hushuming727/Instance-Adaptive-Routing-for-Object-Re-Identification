import base64
import os
import uuid
import json
from langchain_core.messages import HumanMessage
from langchain.retrievers.multi_vector import MultiVectorRetriever
from langchain.storage import InMemoryStore
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from BLIP2use import get_demo_text_and_image

# Configuration
json_file = "/home/smhu/reiddata/knowledgebase.json"  # 请修改为您的JSON文件路径
llm = ChatOpenAI(model="gpt-4o")
emb = OpenAIEmbeddings()
def load_images_and_texts_from_json(json_file_path):
    """
    Load image paths and corresponding text descriptions from JSON file
    JSON format expected:
    [
        {"image": "path/to/image1.jpg", "text": "description1"},
        {"image": "path/to/image2.jpg", "text": "description2"},
        ...
    ]
    or
    {
        "data": [
            {"image": "path/to/image1.jpg", "text": "description1"},
            ...
        ]
    }
    Returns: (image_paths, text_descriptions)
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Handle different JSON structures
        if isinstance(data, list):
            # Direct list format
            image_data = data
        elif isinstance(data, dict) and 'data' in data:
            # Nested format with 'data' key
            image_data = data['data']
        else:
            print("Unsupported JSON format")
            return [], []
        
        # Extract image paths and corresponding text descriptions
        image_paths = []
        text_descriptions = []
        for item in image_data:
            if 'image' in item and 'text' in item:
                image_path = item['image']
                # Convert to absolute path if relative
                if not os.path.isabs(image_path):
                    # Assume relative to JSON file directory
                    json_dir = os.path.dirname(json_file_path)
                    image_path = os.path.join(json_dir, image_path)
                
                if os.path.exists(image_path):
                    image_paths.append(image_path)
                    text_descriptions.append(item['text'])
                else:
                    print(f"Image not found: {image_path}")
        
        print(f"Loaded {len(image_paths)} image-text pairs from JSON")
        return image_paths, text_descriptions
        
    except FileNotFoundError:
        print(f"JSON file not found: {json_file_path}")
        return [], []
    except json.JSONDecodeError:
        print(f"Invalid JSON format in file: {json_file_path}")
        return [], []

# Load image paths and text descriptions from JSON file
image_paths, text_descriptions = load_images_and_texts_from_json(json_file)

# No text processing needed - using images only for retrieval

def encode_image(image_path):
    """Getting the base64 string"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def image_summarize(img_base64, prompt):
    """Make image summary"""
    chat = ChatOpenAI(model="gpt-4-vision-preview", max_tokens=1024)

    msg = chat.invoke(
        [
            HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"},
                    },
                ]
            )
        ]
    )
    return msg.content


def generate_img_summaries_from_paths(image_paths):
    """
    Generate summaries and base64 encoded strings for images from given paths
    image_paths: List of image file paths
    """

    # Store base64 encoded images
    img_base64_list = []

    # Store image summaries
    image_summaries = []

    # Prompt for image analysis - focusing on visual content only
    prompt = """You are an assistant tasked with analyzing and summarizing images for retrieval. \
    Analyze the visual content, objects, scenes, colors, and any text visible in the image. \
    Create a comprehensive summary that captures all visual elements for optimal retrieval. \
    Focus only on what you can see in the image."""

    # Process each image
    for img_path in image_paths:
        try:
            base64_image = encode_image(img_path)
            img_base64_list.append(base64_image)
            summary = image_summarize(base64_image, prompt)
            image_summaries.append(summary)
            print(f"Processed image: {os.path.basename(img_path)}")
            
        except Exception as e:
            print(f"Error processing image {img_path}: {e}")

    print(f"Successfully processed {len(img_base64_list)} images")
    return img_base64_list, image_summaries


# Generate image summaries from JSON-loaded paths
img_base64_list, image_summaries = generate_img_summaries_from_paths(image_paths)

def create_text_retriever(vectorstore, image_summaries, text_descriptions):
    """
    Create retriever that indexes image summaries and returns corresponding text descriptions
    """

    # Initialize the storage layer
    store = InMemoryStore()
    id_key = "doc_id"

    # Create the multi-vector retriever
    retriever = MultiVectorRetriever(
        vectorstore=vectorstore,
        docstore=store,
        id_key=id_key,
    )

    # Helper function to add documents to the vectorstore and docstore
    def add_documents(retriever, doc_summaries, doc_contents):
        doc_ids = [str(uuid.uuid4()) for _ in doc_contents]
        summary_docs = [
            Document(page_content=s, metadata={id_key: doc_ids[i]})
            for i, s in enumerate(doc_summaries)
        ]
        retriever.vectorstore.add_documents(summary_docs)
        retriever.docstore.mset(list(zip(doc_ids, doc_contents)))

    # Add text descriptions instead of images
    if image_summaries and text_descriptions:
        add_documents(retriever, image_summaries, text_descriptions)
        print(f"Added {len(image_summaries)} image-text pairs to retriever")
    else:
        print("No image-text pairs to add to retriever")

    return retriever


# The vectorstore to use to index the summaries
vectorstore = Chroma(
    collection_name="mm_rag_cj_blog", embedding_function=OpenAIEmbeddings()
)

# Create text retriever
retriever_multi_vector_text = create_text_retriever(
    vectorstore,
    image_summaries,
    text_descriptions,
)

# 删除了不需要的图片显示和处理函数


def extract_text_descriptions(docs):
    """
    Extract text descriptions from retrieved documents
    """
    texts = []
    for doc in docs:
        # Check if the document is of type Document and extract page_content if so
        if isinstance(doc, Document):
            texts.append(doc.page_content)
        else:
            texts.append(str(doc))
    return {"texts": texts}


def text_only_rag_chain(retriever):
    """
    Text-only RAG chain that只返回最相似的一条结果
    """
    # 只检索一条
    retriever.search_kwargs = {"k": 1}

    def extract_first_text(docs):
        if not docs:
            return {"text": "No results found"}
        doc = docs[0]
        if isinstance(doc, Document):
            return {"text": doc.page_content}
        return {"text": str(doc)}

    chain = (
        retriever
        | RunnableLambda(extract_first_text)
        | RunnableLambda(lambda x: x["text"])
    )
    return chain


# Create text-only RAG chain
chain_text_rag = text_only_rag_chain(retriever_multi_vector_text)

# Simplified search function
def search_image_text(query):
    """
    Search for images based on query and return corresponding text descriptions
    
    Args:
        query (str): Search query describing what kind of image you're looking for
        
    Returns:
        str: Text descriptions of matching images
    """
    try:
        result = chain_text_rag.invoke(query)
        return result
    except Exception as e:
        return f"Error during search: {e}"
# —— 优先级提示：模态 > 物体 > 视角 > 外观 ——
PRIORITY_GUIDE = """Prioritize similarity in the following order when retrieving the most relevant image:
1) modality, 2) object, 3) perspective, 4) appearance."""

def summarize_query_image(image_path: str) -> str:
    """
    用和库内一致的视觉摘要方式，把“查询图片”转为文本摘要
    （保持与 generate_img_summaries_from_paths 的风格一致，便于向量空间对齐）
    """
    prompt = """You are an assistant tasked with analyzing and summarizing images for retrieval.
Analyze the visual content, objects, scenes, colors, and any text visible in the image.
Create a concise summary that captures key visual elements for retrieval.
Focus only on what you can see in the image."""
    b64 = encode_image(image_path)
    return image_summarize(b64, prompt).strip()

def search_with_text_and_image(text_query: str, query_image_path: str) -> str:
    """
    文字 + 图片 联合检索：
    1) 对查询图片做视觉摘要
    2) 组装“优先级指导 + 用户文字 + 图片摘要”作为复合查询
    3) 走现有的 text-only RAG 链进行检索
    """
    if not os.path.exists(query_image_path):
        return f"Query image not found: {query_image_path}"

    try:
        img_summary = summarize_query_image(query_image_path)
        combined_query = (
            f"{PRIORITY_GUIDE}\n\n"
            f"User text query:\n{text_query}\n\n"
            f"Query image summary:\n{img_summary}\n"
        )
        result = chain_text_rag.invoke(combined_query)
        return result
    except Exception as e:
        return f"Error during multimodal search: {e}"

if __name__ == "__main__":
    # 确保已设置：export OPENAI_API_KEY="你的key"
    demo_text, demo_image = get_demo_text_and_image(
        "/home/smhu/reiddata/market1501/bounding_box_train/0022_c1s1_002401_01.jpg")
    print("\n=== Multimodal Retrieval (text + image) ===")
    print(search_with_text_and_image(demo_text, demo_image))
# Usage example:
# To use this text retrieval system:
# 1. Update the json_file variable to point to your JSON file
# 2. Prepare your JSON file in one of these formats:
#    Format A - Direct list:
#    [
#        {"image": "path/to/image1.jpg", "text": "description1"},
#        {"image": "path/to/image2.jpg", "text": "description2"}
#    ]
#    
#    Format B - Nested with 'data' key:
#    {
#        "data": [
#            {"image": "path/to/image1.jpg", "text": "description1"},
#            {"image": "path/to/image2.jpg", "text": "description2"}
#        ]
#    }
# 3. Set your OpenAI API key in environment variables
# 4. Run: result = chain_text_rag.invoke("Your question about the images")
#    This will return the text description of the matching image

# Example queries:
# - "Find information about cars"
# - "Show text about people"
# - "What text describes outdoor scenes?"
# - "Find descriptions containing specific keywords"
