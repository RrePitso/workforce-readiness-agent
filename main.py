from src.agent import get_recommendation, request_approval

while True:
    q = input("\nAsk the agent (or 'quit'): ").strip()
    if q.lower() == "quit":
        break
    request_approval(get_recommendation(q))