"""ComfyUI-native loader for the repacked NVIDIA Qwen3.8-27B checkpoint."""
import folder_paths

LABEL = "Qwen3.8-27B NVIDIA NVFP4 (ComfyUI)"
FILENAME = "Qwen3.8-27B-NVIDIA-NVFP4.safetensors"


def load():
    from comfy import sd

    path = folder_paths.get_full_path_or_raise("text_encoders", FILENAME)
    return sd.load_clip([path], embedding_directory=folder_paths.get_folder_paths("embeddings"),
                        clip_type=sd.CLIPType.QWEN_IMAGE)


def generate(clip, prompt, image, video, max_tokens, seed):
    tokens = clip.tokenize(prompt, image=image, video=video, min_length=1, thinking=False)
    output = clip.generate(tokens, max_length=max_tokens, do_sample=False, seed=seed, mtp=False)
    return clip.decode(output).rpartition("</think>")[-1].strip()


def unload(clip):
    from comfy import model_management as mm

    patcher = clip.patcher
    others = [entry for entry in mm.current_loaded_models if entry.model is not patcher]
    mm.free_memory(1 << 60, patcher.load_device, keep_loaded=others)
