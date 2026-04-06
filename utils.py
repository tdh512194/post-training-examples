import gc
import time
import torch

def clear_memory(globals_var=globals()):
    # Delete variables if they exist in the current global scope
    if 'inputs' in globals_var: del globals_var['inputs']
    if 'model' in globals_var: del globals_var['model']
    if 'processor' in globals_var: del globals_var['processor']
    if 'trainer' in globals_var: del globals_var['trainer']
    if 'peft_model' in globals_var: del globals_var['peft_model']
    if 'bnb_config' in globals_var: del globals_var['bnb_config']
    time.sleep(2)

    # Garbage collection and clearing CUDA memory
    gc.collect()
    time.sleep(2)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    time.sleep(2)
    gc.collect()
    time.sleep(2)

    print(f"GPU allocated memory: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"GPU reserved memory: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")



def check_with_llm(check_df, model, processor, 
                   write_to_column='is_correct', 
                   output_column='answer',
                   gt_column='label'):
    """
    Use Qwen3-8B to compare with groundtruth.
    pass model and processor of qwen3-8b to the function to use
    """
    compare_prompt = "You have to compare if the answer is correct compared with groundtruth. Just answer concisely with True/False"

    def build_compare_txt(ans, gt):
        return f"""\nAnswer: {ans}\nGroundtruth: {gt}"""

    for i,c in tqdm.tqdm(check_df.iterrows(), total=len(check_df)):
        if check_df.at[i, write_to_column] == True:
            continue
    
        # 1) Build batched messages: one conversation per image
        messages_batch = []
        for answer in [c[output_column]]:
            text_message = build_compare_txt(answer, c[gt_column])
            messages_batch.append(
                [
                    {
                        "role": "system",
                        "content": compare_prompt
                    },
                    {
                        "role": "user",
                        "content": text_message
                    },
                ]
            )
    
        # 2) Tokenize as a batch
        inputs = processor.apply_chat_template(
            messages_batch,
            add_generation_prompt=True,
            enable_thinking=False,
            padding=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
    
        # move to device WITHOUT changing dtypes of input_ids
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
        input_len = inputs["input_ids"].shape[-1]
    
        # 3) Generate for the whole batch
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=5,
                cache_implementation="static"
            )
    
        # 4) Batch decode
        out_ids = outputs[:, input_len:]             # shape: [B, T]
        decoded_batch = processor.batch_decode(
            out_ids,
            skip_special_tokens=True
        )
    
        # 5) Add to answer_variants list
        is_correct = decoded_batch[0]
        is_correct = 'true' in is_correct.lower()
        check_df.at[i,write_to_column] = is_correct
    return check_df[write_to_column].mean()