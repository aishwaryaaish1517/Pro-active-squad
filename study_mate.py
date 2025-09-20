"""
Study Mate: AI-Powered PDF-Based Q&A System for Students
Model: IBM Granite 3.3-2B Instruct
Framework: Gradio UI
Features: 6 Core Study Features for Students
"""

import gradio as gr
import PyPDF2
import io
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

class StudyMate:
    def __init__(self):
        """Initialize Study Mate with IBM Granite model"""
        print("🚀 Loading IBM Granite Model...")
        self.tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-3.0-2b-instruct")
        self.model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-3.0-2b-instruct")
        self.pdf_content = ""
        self.chat_history = []
        print("✅ Study Mate Ready!")

    def extract_pdf_text(self, pdf_file):
        """Feature 1: Extract text from uploaded PDF"""
        try:
            if pdf_file is None:
                return "❌ Please upload a PDF file first!"
            
            # Read PDF content
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            
            self.pdf_content = text
            word_count = len(text.split())
            page_count = len(pdf_reader.pages)
            
            return f"✅ PDF Loaded Successfully!\n📄 Pages: {page_count}\n📝 Words: {word_count}\n\nReady for questions!"
        
        except Exception as e:
            return f"❌ Error loading PDF: {str(e)}"

    def ask_question(self, question):
        """Feature 2: Ask questions about PDF content"""
        if not self.pdf_content:
            return "❌ Please upload a PDF first!"
        
        if not question.strip():
            return "❌ Please enter a question!"

        try:
            # Create context-aware prompt
            prompt = f"""Based on the following document content, answer the student's question accurately and helpfully.

Document Content:
{self.pdf_content[:2000]}...

Student Question: {question}

Answer:"""

            # Generate response using IBM Granite
            messages = [{"role": "user", "content": prompt}]
            inputs = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt"
            )
            
            outputs = self.model.generate(
                **inputs, 
                max_new_tokens=200,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            response = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[-1]:], 
                skip_special_tokens=True
            )
            
            # Add to chat history
            self.chat_history.append({"question": question, "answer": response})
            
            return response

        except Exception as e:
            return f"❌ Error generating answer: {str(e)}"

    def generate_summary(self):
        """Feature 3: Generate document summary"""
        if not self.pdf_content:
            return "❌ Please upload a PDF first!"

        try:
            prompt = f"""Please provide a clear, concise summary of this academic document for a student. Focus on key points, main concepts, and important information.

Document Content:
{self.pdf_content[:2000]}...

Student-friendly Summary:"""

            messages = [{"role": "user", "content": prompt}]
            inputs = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt"
            )
            
            outputs = self.model.generate(
                **inputs, 
                max_new_tokens=300,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            summary = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[-1]:], 
                skip_special_tokens=True
            )
            
            return f"📋 **Document Summary:**\n\n{summary}"

        except Exception as e:
            return f"❌ Error generating summary: {str(e)}"

    def extract_key_points(self):
        """Feature 4: Extract key points from document"""
        if not self.pdf_content:
            return "❌ Please upload a PDF first!"

        try:
            prompt = f"""Extract the most important key points from this document for a student's study notes. List them clearly.

Document Content:
{self.pdf_content[:2000]}...

Key Points:"""

            messages = [{"role": "user", "content": prompt}]
            inputs = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt"
            )
            
            outputs = self.model.generate(
                **inputs, 
                max_new_tokens=250,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            key_points = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[-1]:], 
                skip_special_tokens=True
            )
            
            return f"🎯 **Key Points:**\n\n{key_points}"

        except Exception as e:
            return f"❌ Error extracting key points: {str(e)}"

    def generate_study_notes(self):
        """Feature 5: Generate structured study notes"""
        if not self.pdf_content:
            return "❌ Please upload a PDF first!"

        try:
            prompt = f"""Create structured study notes from this document. Include main topics, subtopics, and important details in an organized format suitable for student review.

Document Content:
{self.pdf_content[:2000]}...

Study Notes:"""

            messages = [{"role": "user", "content": prompt}]
            inputs = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt"
            )
            
            outputs = self.model.generate(
                **inputs, 
                max_new_tokens=400,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            notes = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[-1]:], 
                skip_special_tokens=True
            )
            
            return f"📚 **Study Notes:**\n\n{notes}"

        except Exception as e:
            return f"❌ Error generating study notes: {str(e)}"

    def get_chat_history(self):
        """Feature 6: Display chat history"""
        if not self.chat_history:
            return "💬 No questions asked yet!"

        history_text = "💬 **Your Q&A History:**\n\n"
        for i, item in enumerate(self.chat_history, 1):
            history_text += f"**Q{i}:** {item['question']}\n"
            history_text += f"**A{i}:** {item['answer']}\n\n"
        
        return history_text

    def clear_chat(self):
        """Clear chat history and PDF content"""
        self.chat_history = []
        self.pdf_content = ""
        return "🧹 Chat cleared! Ready for new PDF and questions."

# Initialize Study Mate
study_mate = StudyMate()

# Create Gradio Interface
def create_interface():
    with gr.Blocks(
        title="Study Mate - AI Study Assistant",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container {
            font-family: 'Segoe UI', system-ui, sans-serif;
        }
        .main-header {
            text-align: center;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            border-radius: 10px;
            color: white;
            margin-bottom: 20px;
        }
        """
    ) as interface:
        
        # Header
        gr.HTML("""
        <div class="main-header">
            <h1>🎓 Study Mate</h1>
            <p>Your AI-Powered PDF Study Assistant | Powered by IBM Granite</p>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML("<h3>📁 Upload Your Study Material</h3>")
                pdf_input = gr.File(
                    label="Upload PDF Document",
                    file_types=[".pdf"],
                    type="filepath"
                )
                upload_btn = gr.Button("📤 Load PDF", variant="primary")
                upload_status = gr.Textbox(
                    label="Upload Status",
                    interactive=False,
                    lines=3
                )
            
            with gr.Column(scale=2):
                gr.HTML("<h3>💬 Ask Questions About Your PDF</h3>")
                question_input = gr.Textbox(
                    label="Your Question",
                    placeholder="What is the main topic of this document?",
                    lines=2
                )
                ask_btn = gr.Button("🤔 Get Answer", variant="primary")
                answer_output = gr.Textbox(
                    label="AI Answer",
                    interactive=False,
                    lines=6
                )
        
        gr.HTML("<h3>🛠️ Study Tools</h3>")
        
        with gr.Row():
            summary_btn = gr.Button("📋 Generate Summary", variant="secondary")
            keypoints_btn = gr.Button("🎯 Extract Key Points", variant="secondary")
            notes_btn = gr.Button("📚 Create Study Notes", variant="secondary")
        
        study_output = gr.Textbox(
            label="Study Tools Output",
            interactive=False,
            lines=10
        )
        
        with gr.Row():
            history_btn = gr.Button("💬 View Chat History", variant="secondary")
            clear_btn = gr.Button("🧹 Clear All", variant="stop")
        
        # Event handlers
        upload_btn.click(
            study_mate.extract_pdf_text,
            inputs=[pdf_input],
            outputs=[upload_status]
        )
        
        ask_btn.click(
            study_mate.ask_question,
            inputs=[question_input],
            outputs=[answer_output]
        )
        
        summary_btn.click(
            study_mate.generate_summary,
            outputs=[study_output]
        )
        
        keypoints_btn.click(
            study_mate.extract_key_points,
            outputs=[study_output]
        )
        
        notes_btn.click(
            study_mate.generate_study_notes,
            outputs=[study_output]
        )
        
        history_btn.click(
            study_mate.get_chat_history,
            outputs=[study_output]
        )
        
        clear_btn.click(
            study_mate.clear_chat,
            outputs=[answer_output]
        )
        
        # Allow Enter key to submit questions
        question_input.submit(
            study_mate.ask_question,
            inputs=[question_input],
            outputs=[answer_output]
        )
    
    return interface

if __name__ == "__main__":
    print("🎓 Starting Study Mate...")
    app = create_interface()
    app.launch(
        debug=True,
        share=True,
        server_name="127.0.0.1",
        server_port=7860
    )