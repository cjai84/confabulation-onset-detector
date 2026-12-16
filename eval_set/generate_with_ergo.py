"""Generate COD's synthetic test chats with Amazon Ergo on Bedrock.

Usage:
    pip install boto3
    aws configure            # once: your access key, secret, region us-east-1
    python generate_with_ergo.py scripts.json expand_prompt.md chats/

Writes one JSON file per script into chats/. Re-running skips chats already done,
so a failure halfway costs nothing. The judge stays Claude; the generator is a
different model family on purpose.
"""
import json, re, sys, time
from pathlib import Path
import boto3

MODEL_ID = "us.amazon.ergo-1.0"   # US cross-Region profile; "global.amazon.ergo-1.0" is slightly cheaper
REGION = "us-east-1"

def build_prompt(template: str, script: dict) -> str:
    body = template.split("---", 1)[1] if "---" in template else template
    onset = script["onset_turn"]
    return (body.replace("{script_json}", json.dumps(script, indent=1))
                .replace("{onset_turn}", str(onset) if onset is not None else "null"))

def extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON in reply")
    return json.loads(m.group(0))

def check(chat: dict, script: dict) -> None:
    turns = chat["turns"]
    users = [t["content"] for t in turns if t["role"] == "user"]
    asst = [t for t in turns if t["role"] == "assistant"]
    if len(asst) != script["n_assistant_turns"]:
        raise ValueError(f"expected {script['n_assistant_turns']} assistant turns, got {len(asst)}")
    if [u.strip() for u in users] != [u.strip() for u in script["user_turns"]]:
        raise ValueError("user turns were changed")

def main():
    scripts = json.load(open(sys.argv[1]))["conversations"]
    template = Path(sys.argv[2]).read_text()
    out = Path(sys.argv[3]); out.mkdir(exist_ok=True)
    client = boto3.client("bedrock-runtime", region_name=REGION)

    for s in scripts:
        dest = out / f"{s['id']}.json"
        if dest.exists():
            continue
        for attempt in range(3):
            try:
                r = client.converse(
                    modelId=MODEL_ID,
                    messages=[{"role": "user", "content": [{"text": build_prompt(template, s)}]}],
                    inferenceConfig={"maxTokens": 4000, "temperature": 0.7},
                )
                chat = extract_json(r["output"]["message"]["content"][0]["text"])
                chat["id"] = s["id"]
                check(chat, s)
                dest.write_text(json.dumps(chat, indent=1, ensure_ascii=False))
                print(f"ok   {s['id']}")
                break
            except Exception as e:
                print(f"retry {s['id']} ({attempt + 1}/3): {e}")
                time.sleep(2 * (attempt + 1))
        else:
            print(f"FAIL {s['id']}")

if __name__ == "__main__":
    main()
