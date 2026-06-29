# =========================
# LLM 및 임베딩 모델 로드
# Qwen1.5-0.5B-Chat (로컬 CPU), BAAI/bge-m3 임베딩 (internal 전용)
# =========================
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

# =========================
# LLM: Qwen1.5-0.5B-Chat (로컬 CPU, internal 전용)
# =========================
model_id = "Qwen/Qwen1.5-0.5B-Chat"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    torch_dtype=torch.float32,
).to("cpu")

# 그리디 디코딩 강제 설정 — 샘플링 관련 파라미터를 모두 비활성화해 결정적(deterministic) 출력을 보장
gc = model.generation_config
gc.do_sample = False
gc.temperature = None
gc.top_p = None
gc.top_k = None
gc.typical_p = None
gc.num_beams = 1
gc.use_cache = True
model.generation_config = gc


def hf_generate_answer(prompt: str,
                       max_input_tokens: int = 1536,
                       max_new_tokens: int = 128) -> str:
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_input_tokens)
    input_ids = enc.input_ids.to(model.device)
    attention_mask = enc.attention_mask.to(model.device)
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)


# =========================
# 임베딩: BAAI/bge-m3 (internal 전용)
# =========================
bge_embedder = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    cache_folder="./hf_models",
    model_kwargs={"trust_remote_code": True},
    encode_kwargs={"normalize_embeddings": True},  # cosine 정규화
)
