# AI Research Tool
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import PromptTemplate

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = 'deepseek-ai/DeepSeek-V3.2-Exp',
    task= 'text-generation',
    huggingfacehub_api_token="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"
)
model = ChatHuggingFace(llm=llm)



# Page Configuration (Dark Mode)
# ----------------------------------------------------
st.set_page_config(page_title="AI Research Tool", layout="centered")

# Custom CSS for Dark Theme
st.markdown(
    """
    <style>
    body {
        background-color: #0e1117;
        color: #e0e0e0;
    }
    .stApp {
        background-color: #0e1117;
    }
    .stSelectbox label, .stHeader, .stMarkdown, .stButton button {
        color: #e0e0e0 !important;
    }
    .stButton>button {
        background-color: #262730;
        color: white;
        border-radius: 8px;
        border: 1px solid #3a3b3c;
    }
    .stButton>button:hover {
        background-color: #333333;
        color: #00c0ff;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Sidebar: About Section
# ----------------------------------------------------
st.markdown("""
    <style>
        /* Dark theme for sidebar */
        [data-testid="stSidebar"] {
            background-color: #1e1e1e;
            color: #e0e0e0;
        }
        /* Style markdown headers and text inside sidebar */
        [data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4 {
            color: #00ffcc;
        }
        /* Add padding and styling to about section */
        .about-box {
            background-color: #2a2a2a;
            border-radius: 10px;
            padding: 15px;
            box-shadow: 0px 0px 10px rgba(0, 255, 204, 0.2);
            margin-bottom: 20px;
        }
    </style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("<div class='about-box'>", unsafe_allow_html=True)
    st.markdown("### About This Tool")
    st.markdown(
        """
        **AI Research Summarizer**  
        Summarize top research papers in various explanation styles and lengths.

        ** Created By:**  
        *Khazar Shahid*

        ** Technologies Used:**  
        - LangChain  
        - Hugging Face  
        - Streamlit  
        - Python  
        """
    )
    st.markdown("---")
    st.markdown(" *Powered by Hugging Face LLMs*")
    st.markdown("</div>", unsafe_allow_html=True)


st.markdown("""
    <h1 style='text-align: center; color: #00ffcc; text-shadow: 0 0 15px rgba(0,255,204,0.6);'>
        🔬 AI Research Summarizer Tool
    </h1>
""", unsafe_allow_html=True)

# st.header('Research Tool')

paper_input = st.selectbox("Select the Research Paper Name", ["Select...", "Attention is All you need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"])

style_input = st.selectbox("Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"])

length_input = st.selectbox("Select Explanation length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"])

# Template
template = PromptTemplate(
    template=""" 
Please Summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {style_input}
Explanation Length: {length_input}
Language: English
1. Mathematical Details:
   - Include relevant mathematical equations if present in the paper.
   - Explain the mathematical concepts using simple, intuitive code snippets where applicable.
2. Analogies:
   - Use relatable analogies to simplify complex ideas.
If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.
Ensure the summary is clear, accurate, and aligned with the provided style and length.
""",
input_variables=['paper_input', 'style_input', 'length_input']
)

# Model Execution
# ----------------------------------------------------
if st.button("🔍 Summarize"):
    if paper_input == "Select...":
        st.warning("⚠️ Please select a research paper first.")
    else:
        filled_prompt = template.format(
            paper_input=paper_input,
            style_input=style_input,
            length_input=length_input,
        )

        with st.spinner("⏳ Generating summary... Please wait."):
            try:
                result = model.invoke(filled_prompt)
                st.success("✅ Summary generated successfully!")
                st.markdown("### 🧩 Research Summary:")
                st.write(result.content)
            except Exception as e:
                st.error(f"❌ Error: {e}")
