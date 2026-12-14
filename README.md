# translate

Microsserviço do Gatuno que traduz páginas de mangá: detecta os balões e textos, faz OCR, traduz com um LLM via endpoint compatível com OpenAI, apaga o texto original e desenha a tradução na imagem.

O serviço é o binário `translate-worker`, que consome pedidos do Kafka e lê e grava as páginas no S3 (RustFS). A CLI `translate-page` roda o mesmo pipeline sobre imagens do disco, para testes e medição de tempo.

## Pipeline

| Estágio | Implementação | Modelo (licença) |
|---|---|---|
| Detecção | `src/detect.rs` | [`ogkalu/comic-text-and-bubble-detector`](https://huggingface.co/ogkalu/comic-text-and-bubble-detector), RT-DETR-v2 (Apache-2.0) |
| Agrupamento e ordem de leitura | `src/layout.rs`, `src/mask.rs` | — |
| OCR japonês | `src/ocr/manga.rs` | [`mayocream/manga-ocr-onnx`](https://huggingface.co/mayocream/manga-ocr-onnx), export de `kha-white/manga-ocr-base` (Apache-2.0) |
| OCR coreano, inglês e outras línguas latinas | `src/ocr/paddle.rs` | PP-OCRv5 mobile: [detecção de linhas](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx) + reconhecimento [`korean`](https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx), [`en`](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx) ou [`latin`](https://huggingface.co/PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx) (Apache-2.0) |
| Tradução | `src/translator.rs` | qualquer endpoint `/chat/completions` compatível com OpenAI, com saída em JSON Schema |
| Remoção do texto | `src/inpaint.rs` | preenchimento com a cor do papel; se o fundo não for uniforme, [`ogkalu/lama-manga-onnx-dynamic`](https://huggingface.co/ogkalu/lama-manga-onnx-dynamic) (Apache-2.0) |
| Renderização | `src/render.rs` | fonte [Comic Neue Bold](https://github.com/crozynski/comicneue) (SIL OFL 1.1) |

A inferência usa ONNX Runtime pela crate [`ort`](https://crates.io/crates/ort). O build baixa os binários estáticos do ONNX Runtime para glibc x86_64.

## Como usar

```bash
# Modelos e fonte, fixados por revisão e verificados por sha256 (~875 MB em ./models)
./scripts/download-models.sh

cargo build --release

# Só mede os estágios, sem LLM (o texto original é mantido)
./target/release/translate-page --no-translate --debug --out out pagina.jpg

# Tradução completa; vale para qualquer endpoint compatível com OpenAI
LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:14b \
  ./target/release/translate-page --source ja --target pt-BR --out out p1.jpg p2.jpg
```

Para cada página, a CLI grava em `--out`:

- `<página>.png`: a página traduzida;
- `<página>.json`: detecções, textos lidos, traduções, método de limpeza e tamanho de fonte de cada região, além dos tempos por estágio;
- `<página>.detections.png`: a página original com as detecções desenhadas (só com `--debug`).

As páginas passadas juntas são tratadas como um capítulo: as anteriores entram como contexto da tradução das seguintes.

| Opção | Padrão | Descrição |
|---|---|---|
| `--source` / `--target` | `ja` / `pt-BR` | idiomas de origem (`ja`, `ko`, `en` ou outra língua latina) e de destino |
| `--page-direction` | `rtl` para `ja`, `ltr` para os demais | ordem de leitura da página; um mangá traduzido para coreano ou inglês continua `rtl` |
| `--font` | Comic Neue Bold | arquivo TTF/OTF usado na tradução |
| `--case` | `auto` | caixa das letras: `auto` usa maiúsculas quando o texto original é todo em maiúsculas; `upper` sempre; `preserve` mantém o que o LLM devolveu |
| `--threads` | `4` | threads intra-op por sessão ONNX |
| `--detector` | `detector.onnx` | pesos do detector (`detector_int8.onnx` também é baixado) |
| `--lama-context` | `64` | pixels de contexto em volta de cada área enviada ao LaMa |
| `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | Ollama local | endpoint do LLM |

## Serviço (Kafka)

O worker traduz um capítulo por vez: a tradução de cada página usa as anteriores como contexto, e o pipeline já ocupa a CPU. Para traduzir capítulos em paralelo, suba mais instâncias com o mesmo `KAFKA_GROUP_ID` e partições suficientes no tópico de entrada.

```mermaid
sequenceDiagram
    participant API as api
    participant T as translate-worker
    participant S3 as RustFS
    participant FP as file-processor
    API->>T: translation.chapter.requested
    T->>S3: baixa as páginas (books)
    T->>S3: grava os PNG traduzidos (processing)
    T->>FP: image.processing.requested (uma por página)
    T->>API: translation.chapter.completed
    FP->>API: image.processing.completed (WebP em books)
```

As páginas traduzidas seguem o mesmo caminho das páginas do scraper: o PNG vai para `processing/<shard>/<uuidv7>.png`, o file-processor gera o WebP em `books/` e a api associa os dois pelo `rawPath`.

### Contrato

Todos os payloads são JSON em camelCase, sem envelope, como nos outros serviços.

**Entrada: `translation.chapter.requested`** (chave: `chapterId`)

```json
{
  "jobId": "…",
  "chapterId": "…",
  "bookId": "…",
  "sourceLanguage": "en",
  "targetLanguage": "pt-BR",
  "readingDirection": "rtl",
  "pages": [{ "index": 1, "path": "ab/0190….webp" }]
}
```

- `pages[].path` é a chave no bucket `SOURCE_BUCKET`, como a api guarda em `page.path`.
- `readingDirection` (`rtl` ou `ltr`) é opcional. Sem ele, só o japonês é lido da direita para a esquerda. Um mangá japonês traduzido para inglês ou coreano continua `rtl`, e o idioma do texto não revela isso; a api deve enviar o campo com base no idioma original da obra.

**Saídas**

| Tópico | Chave | Quando |
|---|---|---|
| `image.processing.requested` | `rawPath` | uma mensagem por página traduzida, no formato do scraper |
| `translation.chapter.completed` | `chapterId` | todas as páginas traduzidas e entregues ao file-processor |
| `translation.chapter.failed` | `chapterId` | o pedido foi para a DLQ |
| `translation.chapter.requested.dlq` | a original | a mensagem original, intacta, com os cabeçalhos `x-error`, `x-error-stage`, `x-original-topic`, `x-original-partition`, `x-original-offset` e `x-failed-at` |

```json
{
  "jobId": "…", "chapterId": "…", "bookId": "…",
  "sourceLanguage": "en", "targetLanguage": "pt-BR",
  "totalPages": 1,
  "pages": [{ "index": 1, "sourcePath": "ab/0190….webp", "path": "processing/cd/0193….png" }]
}
```

`translation.chapter.failed` tem `jobId`, `chapterId`, `error` (o estágio: `decode`, `validate`, `translate` ou `timeout`) e `message`.

### Entrega e falhas

A semântica é a do `handleWithRetry` do file-processor:

- **Commit:** o offset só é confirmado depois que o resultado foi publicado, seja a conclusão ou a DLQ com o evento de falha.
- **Retry:** um erro transitório (S3, LLM, Kafka) repete o capítulo inteiro até `KAFKA_MAX_DELIVERY_TRIES` vezes, com backoff exponencial.
- **Falha definitiva:** JSON inválido, pedido inválido, página inexistente ou imagem ilegível vai direto para a DLQ.
- **Ordem de trabalho:** todas as páginas são baixadas antes da tradução, para que uma página ausente não gaste chamadas ao LLM.
- **Limpeza:** se uma tentativa falha, os PNG que ela já tinha gravado são apagados.
- **Desligamento:** com SIGTERM, o worker termina a página atual e para. O capítulo fica sem commit e é entregue de novo; por isso o compose usa `stop_grace_period: 3m`.
- **Timeout:** `PROCESS_TIMEOUT` vale por tentativa e é verificado entre as páginas. O `max.poll.interval.ms` do consumer é calculado para cobrir todas as tentativas.

A entrega é *at-least-once*. Se a publicação falhar depois do upload, o capítulo é refeito, e a api pode receber o mesmo `jobId` duas vezes.

### Configuração

Todas as variáveis estão em [`.env.example`](.env.example). Os nomes seguem os do file-processor onde coincidem, e as durações aceitam o formato do Go (`500ms`, `90s`, `1h30m`). Os modelos de OCR são carregados no primeiro capítulo de cada idioma.

### Observabilidade

| Rota (porta `HEALTH_PORT`, padrão 8081) | |
|---|---|
| `/healthz` | o processo está de pé |
| `/readyz` | modelos carregados e o consumer falando com o Kafka |
| `/metrics` | `translate_chapters_total{outcome}`, `translate_pages_total{source,target}` e `translate_stage_duration_seconds{stage}` (`download`, `detect`, `ocr`, `translate`, `erase`, `render`, `upload` por página; `chapter` por capítulo) |

Os logs saem em JSON com `APP_ENV=production` e em texto legível nos demais ambientes. O nível é controlado por `RUST_LOG`.

### Docker

```bash
cp .env.example .env
docker compose -f docker-compose.prod.yml up --build
```

A imagem traz os modelos (~875 MB) em `/models`, baixados e verificados no build. A base é Debian trixie: o ONNX Runtime pré-compilado exige glibc 2.38 ou mais nova, o que descarta o Alpine e o Debian bookworm. O build precisa de cmake, que o Dockerfile instala, para compilar o librdkafka.

## Testes

```bash
cargo test
```

Os testes de renderização usam a fonte em `models/` e são pulados se `scripts/download-models.sh` ainda não tiver rodado.

## Licença

GPL-3.0. Veja [LICENSE](LICENSE).
