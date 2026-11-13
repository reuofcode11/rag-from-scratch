# Fine-tuning versus RAG

Fine-tuning changes the weights of a model by training it further on your own examples. It is useful for teaching a consistent style, format, or specialized behavior. Fine-tuning is a poor way to add facts that change often, because every update needs another training run.

RAG leaves the model unchanged and supplies fresh knowledge in the prompt. It is the better choice when information changes frequently, when answers must cite sources, or when you need to control which documents the model can see.

A simple rule: use RAG for knowledge and fine-tuning for behavior. Many production systems combine both.
