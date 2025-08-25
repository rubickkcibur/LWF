import sys
import jsonlines
if __name__ == "__main__":
    _, raw_data, score_file, output_path, order = sys.argv
    assert order == "descending" or order == "ascending"
    objs = []
    scores = []
    with jsonlines.open(raw_data, "r") as fr:
        for obj in fr:
            objs.append(obj)
    with jsonlines.open(score_file, "r") as fr:
        for obj in fr:
            if isinstance(obj["score"], str) and obj["score"] == "NA":
                scores.append(1e6 if order == "ascending" else -1e6)
            else:
                scores.append(obj["score"])
    all_objs = [
        (x, y)
        for x, y in zip(objs, scores)
    ]
    all_objs.sort(key = lambda x: x[1], reverse = (order == "descending"))
    with jsonlines.open(output_path, "w") as writer:
        for obj in all_objs:
            writer.write({
                **obj[0],
                "score": obj[1]
            })
    print("Combining generate unlearning sample in {} by {} order".format(raw_data, order))
