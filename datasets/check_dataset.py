# 检查数据重复率
def check_duplicate_ratio():
    data_path = "pretrain_hq.jsonl"
    with open(data_path, "r") as f:
        texts = [line.strip() for line in f.readlines()]
    seen = set()
    duplicates = 0
    for text in texts:
        if text in seen:
            duplicates += 1
        seen.add(text)
    print(f"Duplicates: {duplicates}")
    print(f"Total: {len(texts)}")
    print(f"Duplicate ratio: {duplicates / len(texts)}")

if __name__ == "__main__":
    check_duplicate_ratio()
