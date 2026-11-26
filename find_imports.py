import os, re, json
root = r"c:/Users/saxen/.gemini/antigravity/scratch/NexusAI"
patterns = [r'from\\s+agent\\s+import', r'from\\s+services\\s+import', r'from\\s+tools\\s+import']
matches = []
for dirpath, _, files in os.walk(root):
    for f in files:
        if f.endswith('.py'):
            path = os.path.join(dirpath, f)
            with open(path, encoding='utf-8') as fp:
                for i, line in enumerate(fp, start=1):
                    for pat in patterns:
                        if re.search(pat, line):
                            matches.append({"file": path, "line": i, "text": line.strip()})
print(json.dumps(matches, indent=2))
