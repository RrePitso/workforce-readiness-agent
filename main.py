from src.agent import get_recommendation, request_approval

while True:
    q = input("\nAsk the agent (or 'quit'): ").strip()
    if not q:
        continue
    if q.lower() == "quit":
        break
    try:
        request_approval(get_recommendation(q))
    except Exception as e:
        print(f"Sorry, that request failed: {e}\nPlease try again.")