from fastapi import FastAPI, UploadFile, File, Form
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
import os, shutil

app = FastAPI()

# 1. Cấu hình Model & Embedding (Dùng Ollama Native trên Mac)
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
embeddings = OllamaEmbeddings(model="bge-m3", base_url=OLLAMA_URL)
llm = OllamaLLM(model="qwen2.5:7b-instruct-q4_K_M", base_url=OLLAMA_URL)

# 2. Khởi tạo Vector DB (Đường dẫn ảo trong Docker)
vector_db = Chroma(persist_directory="/app/vector_db", embedding_function=embeddings)

# 3. API Nạp tài liệu
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        temp_path = f"./{file.filename}"
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Kiểm tra file có tồn tại không
        if not os.path.exists(temp_path):
            return {"status": "error", "message": "Không thể lưu file tạm"}

        loader = PyPDFLoader(temp_path)
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
        chunks = splitter.split_documents(docs)
        
        vector_db.add_documents(chunks)
        os.remove(temp_path)
        return {"status": "success", "chunks": len(chunks)}
    except Exception as e:
        # Trả về lỗi dạng JSON thay vì để server crash
        return {"status": "error", "message": str(e)}
        
# 4. API Chat (Chuẩn hiện đại v0.3)
@app.post("/chat")
async def chat_endpoint(query: str = Form(...)):
    # 1. Tìm kiếm tài liệu liên quan
    docs = vector_db.similarity_search(query, k=5) # Tăng k lên 5 để lấy nhiều ngữ cảnh hơn
    
    # Ghép nội dung và ghi chú nguồn (metadata)
    context_list = []
    for i, d in enumerate(docs):
        page = d.metadata.get("page", "không rõ")
        context_list.append(f"[Đoạn {i+1} - Trang {page}]: {d.page_content}")
    
    context = "\n\n".join(context_list)

    # 2. System Prompt "Thiết quân luật" dành riêng cho Qwen 2.5
    system_instruction = """Bạn là một chuyên gia phân tích tài liệu nội bộ. 
    NHIỆM VỤ: Trả lời câu hỏi dựa DUY NHẤT vào ngữ cảnh được cung cấp bên dưới.
    QUY TẮC:
    1. Nếu thông tin KHÔNG có trong ngữ cảnh, hãy trả lời: 'Rất tiếc, tài liệu "Muôn Kiếp Nhân Sinh" mà bạn nạp vào không đề cập đến chi tiết này.'
    2. Tuyệt đối KHÔNG sử dụng kiến thức bên ngoài của bạn.
    3. Luôn trích dẫn rõ bạn lấy thông tin từ [Đoạn số mấy - Trang mấy] ở cuối câu trả lời.
    4. Trả lời bằng tiếng Việt lịch sự."""

    prompt = f"""<|im_start|>system
    {system_instruction}<|im_end|>
    <|im_start|>user
    NGỮ CẢNH:
    {context}

    CÂU HỎI: {query}<|im_end|>
    <|im_start|>assistant
    """
    
    response = llm.invoke(prompt)
    return {"answer": response}