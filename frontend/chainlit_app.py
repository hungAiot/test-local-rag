"""Chainlit frontend for Agentic RAG system."""
import os
import uuid
import httpx
import chainlit as cl
from chainlit.input_widget import Select

BACKEND_URL = os.getenv("BACKEND_URL", "http://backend:8000")


@cl.on_chat_start
async def on_chat_start():
    """Initialize chat session."""
    # Generate session ID
    session_id = str(uuid.uuid4())
    cl.user_session.set("session_id", session_id)
    cl.user_session.set("access_level", "public")
    
    # Send welcome message
    await cl.Message(
        content="""# 🤖 Trợ lý Tra cứu Hành chính

Xin chào! Tôi là trợ lý AI chuyên về văn bản pháp luật và thủ tục hành chính.

**Tôi có thể giúp bạn:**
- 📜 Tra cứu nghị định, thông tư, quy định
- 📋 Hướng dẫn thủ tục hành chính
- 🔍 Tìm kiếm thông tin từ web

**Lưu ý:** Mọi câu trả lời đều có nguồn dẫn rõ ràng.

---
Hãy đặt câu hỏi của bạn!"""
    ).send()
    
    # Role selector settings
    settings = await cl.ChatSettings(
        [
            Select(
                id="access_level",
                label="Quyền truy cập",
                values=["public", "internal", "admin"],
                initial_value="public",
                description="Chọn mức quyền truy cập tài liệu"
            )
        ]
    ).send()

    # Add upload button
    actions = [
        cl.Action(
            name="upload_doc",
            value="upload_doc", 
            label="📂 Tải tài liệu nội bộ",
            description="Tải tài liệu PDF/DOCX lên hệ thống",
            payload={}
        )
    ]
    await cl.Message(content="Hoặc tải lên tài liệu mới:", actions=actions).send()


@cl.on_settings_update
async def on_settings_update(settings):
    """Handle settings update."""
    access_level = settings.get("access_level", "public")
    cl.user_session.set("access_level", access_level)
    
    level_names = {
        "public": "Công dân",
        "internal": "Cán bộ nội bộ",
        "admin": "Quản trị viên"
    }
    
    await cl.Message(
        content=f"✅ Đã chuyển sang quyền: **{level_names[access_level]}**"
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle user message."""
    session_id = cl.user_session.get("session_id")
    access_level = cl.user_session.get("access_level", "public")
    
    # Show thinking indicator
    thinking_msg = cl.Message(content="🔍 Đang phân tích câu hỏi...")
    await thinking_msg.send()
    
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(
                f"{BACKEND_URL}/chat",
                json={
                    "query": message.content,
                    "session_id": session_id,
                    "access_level": access_level
                }
            )
            response.raise_for_status()
            data = response.json()
        
        # Remove thinking message
        await thinking_msg.remove()
        
        # Build response with metadata
        answer = data["answer"]
        citations = data.get("citations", [])
        route = data.get("route", "unknown")
        
        # Route icon
        route_icons = {
            "vectorstore": "📚",
            "websearch": "🌐",
            "hybrid": "📚🌐"
        }
        route_icon = route_icons.get(route, "❓")
        
        # Create elements for citations if any
        elements = []
        if citations:
            citation_text = "\n".join([f"- {c}" for c in citations])
            elements.append(
                cl.Text(
                    name="citations",
                    content=f"**📎 Nguồn tham khảo:**\n{citation_text}",
                    display="side"
                )
            )
        
        # Send response
        await cl.Message(
            content=answer,
            elements=elements,
            author=f"Trợ lý {route_icon}"
        ).send()
        
    except httpx.TimeoutException:
        await thinking_msg.remove()
        await cl.Message(
            content="⏱️ Yêu cầu bị timeout. Vui lòng thử lại với câu hỏi ngắn hơn."
        ).send()
        
    except httpx.HTTPStatusError as e:
        await thinking_msg.remove()
        await cl.Message(
            content=f"❌ Lỗi server: {e.response.status_code}"
        ).send()
        
    except Exception as e:
        await thinking_msg.remove()
        await cl.Message(
            content=f"❌ Lỗi: {str(e)}"
        ).send()


@cl.action_callback("upload_doc")
async def on_upload(action: cl.Action):
    """Handle document upload action."""
    files = None

    # Wait for the user to upload a file
    while files == None:
        files = await cl.AskFileMessage(
            content="Vui lòng tải lên file PDF hoặc DOCX (tối đa 10MB)",
            accept=["application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"],
            max_size_mb=10,
            timeout=180,
        ).send()

    import time
    
    text_file = files[0]
    
    start_time = time.time()
    msg = cl.Message(content=f"⏳ Đang xử lý file `{text_file.name}`...")
    await msg.send()
    
    try:
        # Upload using httpx
        with open(text_file.path, "rb") as f:
            file_content = f.read()
            
        async with httpx.AsyncClient(timeout=600.0) as client:
            response = await client.post(
                f"{BACKEND_URL}/upload",
                files={"file": (text_file.name, file_content, "application/pdf")},
                data={"access_level": "internal"} # Default to internal for uploaded docs
            )
            
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        if response.status_code == 200:
            data = response.json()
            if data["status"] == "success":
                # Backend already includes ✅ in the message
                msg.content = f"{data['message']}\n⏱️ Thời gian xử lý: {elapsed_time:.2f}s"
                await msg.update()
            else:
                msg.content = f"❌ {data['message']}"
                await msg.update()
        else:
            msg.content = f"❌ Lỗi upload: {response.status_code}"
            await msg.update()
            
    except Exception as e:
        msg.content = f"❌ Lỗi: {str(e)}"
        await msg.update()


# File upload handler
@cl.on_chat_resume
async def on_chat_resume(thread):
    """Resume chat session."""
    # Restore session from thread metadata if available
    pass
