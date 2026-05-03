import urllib.request, json, urllib.error, re, time

key = "AIzaSyD1_D0Yt26HdOHer9SyfA01HLJZXUhORZI"
models = ["gemini-2.5-flash-image", "gemini-2.5-flash-lite", "gemini-3.1-flash-image-preview"]

for model in models:
    body = json.dumps({"contents": [{"parts": [{"text": "Say ok"}]}]}).encode()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    try:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        resp = urllib.request.urlopen(req, timeout=30)
        data = json.loads(resp.read())
        print(f"{model}: SUCCESS")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode()
        limit_match = re.search(r"limit: (\d+)", err_body)
        lim = limit_match.group(1) if limit_match else "?"
        print(f"{model}: HTTP {e.code}, limit={lim}")
    except Exception as ex:
        print(f"{model}: ERROR {ex}")
    time.sleep(2)
