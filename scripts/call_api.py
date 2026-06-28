import requests

response = requests.post(
    "http://127.0.0.1:8000/research",
    json={"query": "What are the tradeoffs between using third-party AI research agents and directly using claud or chatgpt directly?"}

)

print (response.json(), response.status_code)

