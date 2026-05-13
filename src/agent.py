import os
from groq import Groq

def agent_answer_from_context(query: str, context_texts: list) -> str:
    """Use Groq to answer a query with optional context."""
    # Check for Groq key first, fallback to the one user already pasted
    api_key = os.getenv("GROQ_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return "Error: GROQ_API_KEY environment variable not set. Please set your API key in the .env file."
    
    client = Groq(api_key=api_key)
    
    context_str = ""
    if context_texts:
        context_str = "Context from knowledge base:\n\n"
        for i, text in enumerate(context_texts, 1):
            context_str += f"[{i}] {text}\n\n"
    
    system_prompt = """You are a helpful assistant. Answer the user's question clearly and concisely.
    If context is provided, use it to inform your answer. If no context is available, provide your best answer."""
    
    user_message = f"{context_str}Question: {query}"
    
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            max_tokens=1024
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error calling Groq API: {str(e)}"
