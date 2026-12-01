import sys

from airllm import AutoModel

MAX_LENGTH = 128

input_text = [
        'What is the capital of United States?',
        #'I like',
    ]


# model_id: a Hugging Face repo id, or the path of a local model directory
def main(platform: str = sys.platform, model_id: str = "garage-bAInd/Platypus2-70B-instruct") -> str:
    model = AutoModel.from_pretrained(model_id)

    if platform == "darwin":
        # The MLX class: numpy ids in, the decoded text out.
        input_tokens = model.tokenizer(input_text,
            return_tensors="np",
            return_attention_mask=False,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True)
        input_ids = input_tokens['input_ids']
        text = model.generate(input_ids, max_new_tokens=20)
        return text

    # The PyTorch classes.
    input_tokens = model.tokenizer(input_text,
        return_tensors="pt",
        return_attention_mask=False,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True)
    generation_output = model.generate(
        input_tokens['input_ids'].to(model.device),
        max_new_tokens=20,
        use_cache=True,
        return_dict_in_generate=True)
    return model.tokenizer.decode(generation_output.sequences[0])


if __name__ == "__main__":
    print(main())
