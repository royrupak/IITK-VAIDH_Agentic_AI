from ollama import chat

prompt = input("Enter your prompt: ")

try:
    response = chat(
        model='gemma4:e4b',
        messages=[{'role': 'user', 'content': prompt}],
    )
    print(response.message.content)
except KeyboardInterrupt:
    print("\nRequest cancelled.")