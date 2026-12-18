# Put this demo on Hugging Face

This folder is a complete Space: the app, both trained models and the forecasts. Nothing else is needed. All commands run from inside this folder, after `pip install -U huggingface_hub` and `hf auth login`.

**Replace an existing Space**, such as `hadasak/SciTrends`. This deletes the old files from the Space; they stay in its history.

```bash
hf upload hadasak/SciTrends . . --repo-type space --delete "*" --commit-message "SciTrends v3"
```

**Create a new Space.** On huggingface.co choose New Space, then Gradio and ZeroGPU hardware, which is free for up to two Spaces per personal account. Then run the command above with the new name.

**Optional.** The app looks up topics outside its list in OpenAlex, which allows about 100 lookups a day without a key. To allow more, create a free key at openalex.org and add it under Settings, Variables and secrets, as a secret named `OPENALEX_API_KEY`.
