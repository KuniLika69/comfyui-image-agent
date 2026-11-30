"""ComfyUI API graphs adapted from the models' public ComfyUI examples."""

from typing import Any

Graph = dict[str, dict[str, Any]]


def node(class_type: str, **inputs: Any) -> dict[str, Any]:
    return {"class_type": class_type, "inputs": inputs}


def make_workflow(
    operation: str,
    prompt: str,
    size: tuple[int, int],
    seed: int,
    prefix: str,
    *,
    upload: str | None,
    strength: float,
) -> Graph:
    if operation == "edit_image":
        graph = {
            "diffusion": node("UNETLoader", unet_name="qwen_image_edit_2511_fp8mixed.safetensors", weight_dtype="default"),
            "sampling": node("ModelSamplingAuraFlow", model=["diffusion", 0], shift=3.1),
            "norm": node("CFGNorm", model=["sampling", 0], strength=1.0),
            "model": node("LoraLoaderModelOnly", model=["norm", 0], strength_model=1.0,
                          lora_name="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"),
            "clip": node("CLIPLoader", clip_name="qwen_2.5_vl_7b_fp8_scaled.safetensors",
                         type="qwen_image", device="default"),
            "vae": node("VAELoader", vae_name="qwen_image_vae.safetensors"),
        }
        for key, text in (("positive", prompt), ("negative", "")):
            encoder = key + "_text"
            graph[encoder] = node("TextEncodeQwenImageEditPlus", clip=["clip", 0],
                                  vae=["vae", 0], image1=["source", 0], prompt=text)
            graph[key] = node("FluxKontextMultiReferenceLatentMethod", conditioning=[encoder, 0],
                              reference_latents_method="index_timestep_zero")
        steps, denoise = 4, 1.0
    else:
        graph = {
            "model": node("UNETLoader", unet_name="z_image_turbo_bf16.safetensors", weight_dtype="default"),
            "clip": node("CLIPLoader", clip_name="qwen_3_4b.safetensors", type="lumina2", device="default"),
            "vae": node("VAELoader", vae_name="ae.safetensors"),
            "positive": node("CLIPTextEncode", text=prompt, clip=["clip", 0]),
            "negative": node("CLIPTextEncode", text="", clip=["clip", 0]),
        }
        steps, denoise = 9, strength if upload else 1.0

    if upload:
        graph["source"] = node("LoadImage", image=upload)
        graph["latent"] = node("VAEEncode", pixels=["source", 0], vae=["vae", 0])
    else:
        width, height = size
        graph["latent"] = node("EmptySD3LatentImage", width=width, height=height, batch_size=1)

    graph["sampler"] = node("KSampler", seed=seed, steps=steps, cfg=1.0, sampler_name="euler",
                            scheduler="simple", denoise=denoise, model=["model", 0],
                            positive=["positive", 0], negative=["negative", 0], latent_image=["latent", 0])
    graph["decode"] = node("VAEDecode", samples=["sampler", 0], vae=["vae", 0])
    graph["save"] = node("SaveImage", images=["decode", 0], filename_prefix=prefix)
    return graph
