# Multimodal을 이용한 Custom RAG 구현

복잡한 표·그림이 포함된 PDF를 **멀티모달 LLM**으로 Markdown으로 변환하고, **Amazon OpenSearch**에 인덱싱한 뒤 **LangGraph Agent**가 하이브리드 검색으로 답변하는 데모 프로젝트입니다.

| 구분 | 설명 |
| --- | --- |
| **대상 문서** | 일반 OCR로 깨지기 쉬운 표·차트·레이아웃이 있는 PDF |
| **인덱싱** | 페이지 → PNG → Bedrock 멀티모달 OCR → parent/child 청크 → OpenSearch (k-NN + lexical) |
| **질의 응답** | React **Agent** UI + **opensearch** MCP, 관련도 grading 후 답변 |
| **UI** | FastAPI + React (`application/server.py`, `application/web/`) |
| **인프라** | S3, Managed OpenSearch, CloudFront, Lambda(S3 삭제 시 벡터 정리) — [`installer.py`](./installer.py)로 배포 |

**관련 예제:** [paddle-ocr](https://github.com/kyopark2014/paddle-ocr) · [multimodal-ocr](https://github.com/kyopark2014/multimodal-ocr)

## 개요

여기에서는 Knowledge Base로 처리하기 어려운 복잡한 RAG 문제를 Multimodal LLM이 직접 파싱하는 방법을 설명합니다. 문서에 복잡한 표나 그림이 있는 경우에 [일반적인 OCR 모델](https://github.com/kyopark2014/paddle-ocr)로 문서를 분석하기 어렵습니다. 반면에 [Multimodal을 이용한 OCR](https://github.com/kyopark2014/multimodal-ocr)은 사람의 관점으로 문서를 정리할 수 있어서, AI application에서 표나 그림을 이해하는데 크게 도움이 됩니다. 

파일업로드시 pdf의 경우에 각 page 단위로 이미지를 추출한 후에 OCR을 수행합니다. 이후 하나의 markdown 파일을 생성한 후에 chunking과 embedding후에 OpenSearch에 document를 추가합니다. Amazon S3에 저장된 파일이 삭제될 경우에는 해당 파일의 meta를 확인하여 OpenSearch에서 관련된 Document를 삭제합니다. OpenSearch에 저장되는 문서의 원할한 검색을 위해 metadata에 파일경로(url), 페이지 번호, 생성일, 생성자와 같은 정보를 추가하여 검색의 정확도를 높일 수 있습니다. 여기서는 데모 application을 위해 **FastAPI + React** UI를 이용합니다. LangGraph agent는 OpenSearch를 검색하는 MCP를 이용하여 관련된 문서를 검색합니다. 이때, hybrid search를 이용해 vector와 lexical로 검색한 결과를 추출하고 관련도를 grading하여 관련도가 높은 문서를 context에 포함하여 적절한 답변을 생성합니다. 

전체 아키텍처는 아래와 같습니다. 개발 환경은 **로컬 PC** 기준입니다.

<img width="775" height="644" alt="image" src="https://github.com/user-attachments/assets/35fb4f3a-0149-4923-be58-a6e34843b8f7" />


1. React UI에서 PDF 업로드 → **S3** `docs/{projectName}/{user_id}/` 저장 (원본 참조용 **CloudFront** URL)
2. [`multimodal.py`](./application/multimodal.py)가 페이지별 이미지 추출 → 멀티모달 LLM으로 **Markdown** 생성
3. 청킹·임베딩 후 **OpenSearch** 적재, 벡터 `id`는 S3 `metadata/*.metadata.json`에 저장
4. **Agent** 질의 시 opensearch MCP로 하이브리드 검색 → grading → 답변 context 구성
5. S3에서 PDF 삭제 시 **Lambda**가 metadata의 `ids`로 OpenSearch 문서 정리


### Operation Architecture

```mermaid
flowchart TB
  subgraph UI["React SPA + FastAPI (server.py)"]
    AUTH["/api/session"]
    TASK["/api/tasks + SQLite"]
    UP["/api/rag/upload PDF"]
    FU["/api/files/upload 첨부"]
    SKUI[Skill / MCP 선택]
    CHAT["/api/tasks/:id/chat SSE"]
  end

  subgraph Indexing["문서 인덱싱"]
    RS["rag_service.ingest_rag_upload"]
    META["KB sidecar .metadata.json"]
    SYNC["multimodal.sync_data_source"]
    P2I[pdf_to_images]
    I2T[img2text]
    AOS[add_to_opensearch]
  end

  subgraph LLM["Amazon Bedrock"]
    BR["ChatBedrock / ChatOpenAI Mantle"]
    EMB["Titan Embeddings"]
  end

  subgraph Skills["Agent Skills (skill.py)"]
    SRC["skills/pdf2img, img2text"]
    BSP[build_skill_prompt]
    GSI[get_skill_instructions]
  end

  subgraph LG["LangGraph Agent (langgraph_agent.py)"]
    RLA[run_langgraph_agent]
    CA[create_agent]
    SG["StateGraph: agent - ToolNode"]
    BT["Built-in: execute_code, read/write_file, bash, upload_file_to_s3, get_current_time"]
    MC[MultiServerMCPClient]
    WIKI["add_to_wiki to Documents/wiki"]
  end

  subgraph MCPServers["MCP Servers (mcp_config.py)"]
    OS["rag-opensearch retrieve"]
    TE[text_extraction]
    AWS[aws_documentation]
    WF[web_fetch]
    WS["websearch AgentCore Gateway"]
  end

  subgraph Search["RAG 검색 (mcp_rag_opensearch.py)"]
    VEC[k-NN vector search]
    LEX[lexical hybrid search]
    GRD[grade_documents]
  end

  subgraph Storage["Storage"]
    ART[".session_storage/user_id/artifacts/"]
    TDB[(tasks.db)]
    S3[(S3: docs/, images/, markdown/, metadata/)]
    OSDB[(Managed OpenSearch)]
  end

  subgraph Cleanup["S3 삭제 정리"]
    LAM[lambda-s3-event-manager]
  end

  AUTH --> TASK
  TASK --> TDB
  UP --> RS
  RS -->|upload_to_s3 + sidecar| S3
  RS --> META
  META --> SYNC
  RS --> SYNC
  SYNC --> P2I --> I2T --> AOS
  I2T --> BR
  AOS --> EMB
  AOS --> OSDB
  AOS --> S3
  FU -->|images/user_id/| S3

  CHAT --> RLA
  SKUI -->|skill_list| BSP

  RLA --> CA
  CA --> SG
  CA --> MC
  SG --> BR
  SG --> BT
  CA --> GSI
  BSP -->|system_prompt| SG
  GSI --> SRC
  MC --> MCPServers
  OS --> VEC
  OS --> LEX
  VEC --> GRD
  LEX --> GRD
  GRD --> BR
  OSDB --> VEC
  OSDB --> LEX
  BT --> ART
  BT --> S3
  RLA -.->|artifacts| WIKI
  S3 -->|ObjectRemoved| LAM
  LAM -->|metadata ids| OSDB
```

| 모드 | 모듈 | 설명 |
|------|------|------|
| **Agent** | `langgraph_agent.run_langgraph_agent` | LangGraph + MCP + Skills (대화 히스토리 off) |
| **Agent (Chat)** | `langgraph_agent.run_langgraph_agent` | LangGraph + MCP + Skills (대화 히스토리 on, `history_mode=Enable`) |



## Managed vs Serverless OpenSearch

Amazon OpenSearch Service는 **Managed(프로비저닝) Domain**과 **Serverless Collection** 두 가지 배포 모델을 제공합니다. [AWS 공식 비교 문서](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/serverless-comparison.html)을 참조합니다. 여기에서는 지식저장소로 managed OpenSearch를 사용합니다. 

| 항목 | Managed OpenSearch (Domain) | Serverless OpenSearch (Collection) |
| --- | --- | --- |
| **기본 단위** | Domain — 사전 프로비저닝된 OpenSearch 클러스터 | Collection — 워크로드별 인덱스 논리 그룹 (클러스터/노드 개념 없음) |
| **용량 관리** | 인스턴스 타입·노드 수·EBS 용량을 직접 설계·조정 | OCU(OpenSearch Compute Unit) 기반 자동 스케일링 |
| **아키텍처** | 인덱싱·검색·스토리지가 동일 인스턴스에 결합 | 인덱싱(ingest)과 검색(query) 분리, S3를 주 스토리지로 사용 |
| **과금** | EC2 인스턴스 시간 + EBS 스토리지 | OCU-hours(ingest/search) + S3 보관 스토리지 |
| **암호화** | 저장 시 암호화 선택 | 저장 시 암호화 필수 |
| **접근 제어** | IAM + Fine-grained access control | Data access policy |
| **API·클라이언트** | OpenSearch Service API, 서명 시 서비스명 `es` | OpenSearch Serverless API, 서명 시 서비스명 `aoss` |
| **지원 API** | OpenSearch API의 부분 집합 | 별도의 부분 집합 (일부 API·플러그인 미지원) |
| **버전 업그레이드** | 수동 업그레이드 (호환성·breaking change 직접 검토) | 자동 업그레이드 (현재 2.17.x 계열) |
| **VPC** | Domain을 VPC 내부에 배치 가능 | Serverless VPC endpoint + network policy |
| **주요 사용 사례** | 예측 가능한 트래픽, 세밀한 튜닝·특정 플러그인 필요 | 간헐적·가변 워크로드, 운영 부담 최소화 |
| **벡터/RAG** | k-NN 인덱스·하이브리드 검색 직접 구성 | Vector search collection 타입 제공 (생성 후 타입 변경 불가) |
| **데이터 마이그레이션** | — | Domain → Collection 자동 마이그레이션 없음 (reindex 필요) |

**Managed OpenSearch**는 EC2 기반 Domain을 직접 구성·튜닝하는 방식입니다. 인스턴스 타입, 샤드, 스토리지, 플러그인, VPC 배치 등을 세밀히 제어할 수 있어 트래픽이 안정적이거나 커스텀 설정이 필요한 RAG·하이브리드 검색에 적합합니다.

**Serverless OpenSearch**는 클러스터 운영 없이 Collection만 생성하면 ingest/search OCU가 자동으로 확장·축소됩니다. S3 기반 분리 아키텍처로 인덱싱과 검색을 독립 스케일링하며, 사용량 기반 과금으로 간헐적·예측 어려운 워크로드에 유리합니다. Vector search collection은 RAG·시맨틱 검색용으로 제공되지만, 지원 API·플러그인 제한과 Domain 간 자동 마이그레이션 부재 등 제약이 있습니다.

이 프로젝트는 LangChain `OpenSearchVectorSearch`에서 `is_aoss=False`로 **Managed Domain**에 연결합니다. 하이브리드 검색(k-NN + lexical)과 parent/child 청크 구조를 직접 제어하기 위한 선택입니다.

## Advanced RAG 기법

RAG의 성능을 높이기 위해 이 프로젝트에 적용한 advanced RAG 기법을 정리합니다. 구현은 주로 [`application/multimodal.py`](./application/multimodal.py)(문서 인덱싱), [`application/mcp_rag_opensearch.py`](./application/mcp_rag_opensearch.py)(검색·하이브리드), [`application/mcp_server_text_extraction.py`](./application/mcp_server_text_extraction.py)(이미지→텍스트)에 있습니다.

### OCR

PDF를 페이지별 PNG로 렌더링한 뒤 멀티모달 LLM으로 Markdown을 추출하고, OpenSearch에 parent/child 청크로 적재합니다. 업로드 시 [`application/services/rag_service.py`](./application/services/rag_service.py)에서 `multimodal.sync_data_source()`를 호출하며, 내부 흐름은 `pdf_to_images` → `img2text` → `add_to_opensearch` 입니다.

Contextual embedding은 `chat.contextual_embedding`이 `'Enable'`일 때 parent/child 청크에 문서 전체 맥락을 붙입니다. 인덱스·검색용 OpenSearch 클라이언트와 벡터스토어는 아래와 같습니다.

[`application/mcp_rag_opensearch.py`](./application/mcp_rag_opensearch.py) — 검색·parent 조회·lexical 하이브리드:

```python
os_client = OpenSearch(
    hosts=[{"host": opensearch_url.replace("https://", ""), "port": 443}],
    http_compress=True,
    http_auth=awsauth,
    use_ssl=True,
    verify_certs=True,
    ssl_assert_hostname=False,
    ssl_show_warn=False,
    connection_class=RequestsHttpConnection,
)
```

[`application/multimodal.py`](./application/multimodal.py) — 문서 추가·삭제 시 벡터스토어:

```python
vectorstore = OpenSearchVectorSearch(
    index_name=index_name,
    is_aoss=False,
    embedding_function=bedrock_embeddings,
    opensearch_url=opensearch_url,
    http_auth=awsauth,
    connection_class=RequestsHttpConnection,
)
```

각 parent 청크가 전체 문서에서 어떤 위치·의미를 갖는지 설명하는 contextual text는 `get_contextual_docs_from_chunks`로 생성합니다 (`chat.get_chat()` 사용).

```python
def get_contextual_docs_from_chunks(whole_doc, splitted_docs):
    contextual_template = (
        "<document>"
        "{WHOLE_DOCUMENT}"
        "</document>"
        "Here is the chunk we want to situate within the whole document."
        "<chunk>"
        "{CHUNK_CONTENT}"
        "</chunk>"
        "Please give a short succinct context to situate this chunk within the overall document for the purposes of improving search retrieval of the chunk."
        "Answer only with the succinct context and nothing else."
        "Put it in <result> tags."
    )
    contextual_prompt = ChatPromptTemplate([("human", contextual_template)])
    # ...
    contextualized_chunk = output[output.find("<result>") + 8 : output.find("</result>")]
    contexualized_docs.append(
        Document(
            page_content="\n" + contextualized_chunk + "\n\n" + doc.page_content,
            metadata=doc.metadata,
        )
    )
```

페이지 이미지에서 텍스트를 뽑을 때는 적절한 성능과 토큰 사용량을 줄이기위해, 200만 픽셀, 5 MB 이하로 resize 한 후에 Bedrock 멀티모달로 Markdown을 추출합니다. [`application/mcp_server_text_extraction.py`](./application/mcp_server_text_extraction.py)의 `_prepare_image_base64` / `_extract_text_with_llm`을 [`multimodal.py`](./application/multimodal.py)의 `_extract_text_from_image`가 호출합니다.

```python
def _extract_text_from_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        raw = f.read()
    b64 = tex._prepare_image_base64(raw)
    raw_text = tex._extract_text_with_llm(b64, LLM_PROMPT)
    return tex._parse_result(raw_text).strip()
```

페이지별 Markdown을 `<page>N</page>` 태그로 이어 `rag_body`를 만든 뒤 `add_to_opensearch(rag_body, ...)`로 인덱싱합니다. S3에는 `markdown/{문서이름}.md`와 `metadata/{문서이름}.metadata.json`(벡터 `ids` 포함)이 저장됩니다.

대화형 **이미지 분석** 모드에서는 [`application/chat.py`](./application/chat.py)의 `extract_text` / `summary_image`로 텍스트 추출과 요약을 수행합니다 (`summary_image(img_base64, instruction)`).

```python
def summary_image(img_base64, instruction):
    query = "이미지가 의미하는 내용을 풀어서 자세히 알려주세요. markdown 포맷으로 답변을 작성합니다."
    if instruction:
        query = f"{instruction}. <result> tag를 붙여주세요. 한국어로 답변하세요."
    messages = [
        HumanMessage(
            content=[
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_base64}"}},
                {"type": "text", "text": query},
            ]
        )
    ]
    result = llm.invoke(messages)
    return result.content
```

### Parent Child Chunking

검색은 작은 **child** 청크로 하고, 답변에 쓰는 본문은 **parent** 청크에서 가져옵니다. [`application/multimodal.py`](./application/multimodal.py)의 `add_to_opensearch`에서 `RecursiveCharacterTextSplitter`로 parent/child를 나눕니다.

```python
parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", " ", ""],
    length_function=len,
)
child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,
    length_function=len,
)
```

parent를 먼저 OpenSearch에 넣고, child metadata에 `parent_doc_id`와 `doc_level`을 넣습니다. contextual embedding이 켜져 있으면 parent에서 얻은 contextual text를 child `page_content` 앞에 붙입니다. 반환된 `ids`는 metadata JSON에 저장되어, [`lambda-s3-event-manager`](./lambda-s3-event-manager/lambda_function.py)가 PDF 삭제 시 OpenSearch 벡터를 지울 때 사용합니다.

```python
parent_doc_ids = vectorstore.add_documents(parent_docs, bulk_size=10000)
ids = parent_doc_ids

for i, doc in enumerate(parent_docs):
    _id = parent_doc_ids[i]
    child_docs = child_splitter.split_documents([doc])
    for _doc in child_docs:
        _doc.metadata["parent_doc_id"] = _id
        _doc.metadata["doc_level"] = "child"

    if chat.contextual_embedding == "Enable":
        contexualized_child_docs = []
        for _doc in child_docs:
            page_content = re.sub(r"\n<page>\d+</page>\n", "", _doc.page_content)
            contexualized_child_docs.append(
                Document(
                    page_content=contexualized_chunks[i] + "\n\n" + page_content,
                    metadata=_doc.metadata,
                )
            )
        child_docs = contexualized_child_docs

    child_doc_ids = vectorstore.add_documents(child_docs, bulk_size=10000)
    ids += child_doc_ids
```

검색 시 [`application/mcp_rag_opensearch.py`](./application/mcp_rag_opensearch.py)는 `metadata.doc_level: child`로 벡터 검색한 뒤, `parent_doc_id`로 parent 본문을 `os_client.get`으로 읽어 reference에 사용합니다. 하이브리드 검색이 켜져 있으면 lexical 검색 결과를 함께 합칩니다.


### Hybrid Search

하이브리드 검색은 **k-NN(vector)** 와 **lexical(BM25)** 결과를 합칩니다. lexical 쪽은 Managed OpenSearch의 선택 플러그인 **analysis-nori**(`opensearch-analysis-nori`)로 한국어 형태소 분석을 합니다.

- Nori는 도메인에 기본 설치되지 않으며, AWS 관리 패키지(`ZIP-PLUGIN`)를 **Associate**해야 합니다. 연결/해제 시 blue/green 배포가 발생할 수 있습니다. ([Packages](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/custom-packages.html), [Supported plugins](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/supported-plugins.html) — OpenSearch 1.3+)
- [`installer.py`](./installer.py)의 `ensure_analysis_nori_plugin()`이 엔진 버전에 맞는 `analysis-nori` 패키지를 찾아 도메인에 연결하고, `_analyze`로 `nori` 사용 가능 여부를 확인합니다. 실패 시 standard analyzer로 인덱스를 만듭니다.
- 검색은 [`mcp_rag_opensearch.py`](./application/mcp_rag_opensearch.py)의 `lexical_search`가 `text`에 `match` 쿼리를 날리며, 인덱싱과 동일 analyzer로 질의도 토큰화됩니다.

#### 구성 요소

| 구성 | 역할 |
|------|------|
| `nori` (built-in analyzer) | tokenizer + 기본 POS 필터 + lowercase |
| `nori_tokenizer` | 형태소 단위 토큰화 (mecab-ko-dic) |
| `nori_part_of_speech` | 지정 품사(`stoptags`) 제거 |
| `nori_readingform` | 한자 → 한글 |
| `nori_number` | 한글 숫자 → 아라비아 숫자 (예: 이천이십삼 → 2023) |
| `lowercase` | 대소문자 정규화 |

`standard` analyzer는 공백/유니코드 분절만 하고 한글 형태소 분석을 하지 않습니다. Nori는 `사용`, `노리`처럼 의미 단위로 분해해 lexical 검색 품질을 높입니다.

#### `nori_tokenizer` 옵션

| 옵션 | 값 | 의미 |
|------|-----|------|
| `decompound_mode` | `none` / `discard`(기본) / `mixed` | 복합명사 처리. `mixed`는 원형+분해 토큰을 모두 저장 |
| `discard_punctuation` | `true`(기본) / `false` | 구두점 제거 |
| `user_dictionary_rules` | 문자열 배열 | 인라인 사용자 사전 (신조어 등) |
| `user_dictionary` | `analyzers/{PackageID}` | S3→Package로 올린 사전 |

예: `강남구청역` + `mixed` → `강남구청역`, `강남`, `구청`, `역` 모두 인덱싱.

#### rag-multimodal과의 대응

[`installer.py`](./installer.py)의 `_rag_index_body(use_nori=True)`가 AWS 커스텀 분석기 패턴과 대응합니다.

| AWS / Nori | 이 프로젝트 |
|------------|-------------|
| `analysis-nori` Associate | `ensure_analysis_nori_plugin()` |
| 커스텀 analyzer | `my_analyzer` (`text` 필드의 `analyzer` / `search_analyzer`) |
| char filter | `html_strip` |
| tokenizer | `nori` → `nori_tokenizer` (`decompound_mode: mixed`, `discard_punctuation: true`) |
| token filters | `nori_number` → `lowercase` → `trim` → `my_nori_part_of_speech` |
| POS stop | `nori_part_of_speech` + `stoptags` (조사·어미·문장부호 등) |
| lexical 검색 | `lexical_search()`의 `match` on `text` |
| Nori 불가 시 | `use_nori=False` → `text`에 standard analyzer |

자세한 활용 예는 [AWS 기술 블로그 – Nori 플러그인](https://aws.amazon.com/ko/blogs/tech/amazon-opensearch-service-korean-nori-plugin-for-analysis/)을 참고하세요.

### 동기화

React UI(`/api/rag/upload`)에서 파일을 업로드하면 아래와 같이 Amazon S3에 파일을 업로드하고, [multimodal.py](./application/multimodal.py)의 sync_data_source를 이용해 RAG로 활용됩니다.


```python
file_name = uploaded_file.name
file_url = chat.upload_to_s3(uploaded_file.getvalue(), file_name)

body = multimodal.sync_data_source(file_url)  # sync uploaded files
```

sync_data_source는 아래와 같이 경로에서 1) 파일명을 추출하고, 2) pdf에서 이미지를 추출한 후에 3) 각 이미지별로 text를 추출하고 OpenSearch에 push합니다.

```python
def sync_data_source(file_url: str) -> Optional[list[str]]:
    """PDF → images → LLM Markdown → S3, then trigger knowledge-base ingestion."""
    stem = _artifact_stem(file_url)
    images = pdf_to_images(file_url)
    extracted_body = img2text(images, filename=stem)
    return extracted_body if extracted_body else None
```

img2text에서는 이미지별로 텍스트를 추출한 뒤 하나의 Markdown 본문으로 합칩니다. 이때, 페이지정보는 <page> tag를 이용해 아래처럼 본문에 삽입합니다. add_to_opensearch는 이를 chunking하여 OpenSearch에 문서로 저장합니다. 저장된 문서의 리스트(ids)는 create_metadata를 이용해 Amazon S3의 metadata에 json으로 저장하여 추후 원본 파일이 업데이트시 OpenSearch의 문서를 삭제할 때에 활용됩니다.

```python
def img2text(images: list[str], filename: Optional[str] = None) -> list[str]:
    # Extract text from each image and save as a markdown file
    pages: list[str] = []
    for i, img_path in enumerate(images, start=1):
        body = _extract_text_from_image(img_path)
        pages.append(body)
    
    extracted_text = '\n'.join(pages)

    # Wrap each page with <page> tags for RAG page metadata
    rag_body = ""    
    for i, page in enumerate(pages):
        tag = f'\n<page>{i+1}</page>\n'
        rag_body += f"{page}{tag}"    

    # add to opensearch
    path = (config.get("sharing_url") or sharing_url or "").rstrip("/")    
    doc_url = f"{path}/{s3_prefix}/{filename}.pdf" if path else ""

    ids = add_to_opensearch(rag_body, name=filename, url=doc_url)

    # metadata for the document
    category = "upload"
    documentId = get_documentId(s3_key, category)
    create_metadata(bucket=s3_bucket, key=s3_key, meta_prefix=meta_prefix, url=doc_url or path + parse.quote(s3_key), category=category, documentId=documentId, ids=ids, files=saved)

    return extracted_text        
```

React UI에서 업로드한 PDF는 S3 `docs/{projectName}/{user_id}/`에 저장됩니다. 사용자가 S3에서 PDF를 삭제하면 **버킷 알림**이 `lambda-s3-event-manager` Lambda를 호출하고, 업로드 시 저장한 `metadata/{user_id}/*.metadata.json`의 `ids`로 OpenSearch 벡터를 정리합니다. 상세 배포는 [installer.md](./installer.md) §4, `python3 installer.py`의 `deploy_lambda_s3_event_manager()`를 참고하세요.

| 구성 | 내용 |
|------|------|
| 알림 대상 | `docs/{projectName}/` 프리픽스 (`s3_docs_prefix`) |
| 이벤트 | `s3:ObjectRemoved:*` (삭제·버전 삭제 등) |
| 수신자 | `lambda-s3-event-manager-for-{project_name}` |
| 알림 ID | `{project_name}-docs-s3-event` |

```mermaid
flowchart LR
    A[S3 docs/ PDF 삭제] --> B[버킷 알림 ObjectRemoved]
    B --> C[Lambda lambda_handler]
    C --> D[metadata.json의 ids]
    D --> E[OpenSearch 벡터 삭제]
    C --> F[companion .md·metadata 삭제]
```

[`lambda-s3-event-manager/lambda_function.py`](./lambda-s3-event-manager/lambda_function.py)는 S3가 넘긴 `event["Records"]`에서 `eventName`이 `ObjectRemoved`로 시작하는 레코드만 처리합니다. handle_pdf_delete는 metadata.json 파일을 읽어서 OpenSearch에 push된 문서들을 정리합니다.

```python
def lambda_handler(event, context):
    for record in event["Records"]:
        bucket = record["s3"]["bucket"]["name"]
        key = record["s3"]["object"]["key"]
        event_name = record["eventName"]

        if event_name.startswith("ObjectRemoved"):
            handle_pdf_delete(bucket, key)  # metadata ids → OpenSearch 삭제
```

### 프로젝트 구조

주요한 파일들과 전체적인 구조는 아래와 같습니다.

```
rag-multimodal/
├── README.md
├── LICENSE
├── requirements.txt              # 루트 Python 의존성
├── run_local.sh                  # React 빌드 + uvicorn :8501
├── installer.py                  # S3·OpenSearch·CloudFront·Lambda 배포
├── installer.md                  # 인프라 배포 상세 가이드
├── uninstaller.py                # 배포된 AWS 리소스 삭제
├── application/
│   ├── server.py                 # FastAPI 진입점 + React SPA 서빙
│   ├── api/                      # REST/SSE 라우터
│   ├── services/rag_service.py   # PDF 업로드 → multimodal OCR → OpenSearch
│   ├── web/                      # React (Vite) UI
│   ├── chat.py                   # Bedrock 채팅, contextual embedding, S3 업로드
│   ├── multimodal.py             # PDF → 이미지 → Markdown → OpenSearch 인덱싱
│   ├── mcp_rag_opensearch.py     # OpenSearch 하이브리드 검색 (Agent MCP)
│   ├── mcp_server_opensearch.py  # OpenSearch MCP 서버
│   ├── mcp_server_text_extraction.py  # 이미지→텍스트 추출 MCP
│   ├── mcp_config.py             # MCP 서버 설정
│   ├── langgraph_agent.py        # LangGraph 에이전트
│   ├── notification_queue.py     # SSE용 알림 큐
│   ├── skill.py                  # Agent 스킬 로딩
│   ├── utils.py
│   ├── info.py
│   ├── config.json               # installer가 갱신 (버킷·OpenSearch URL 등)
│   ├── contents/                 # 샘플 PDF (`global_ship_status.pdf` 등)
│   ├── .session_storage/         # 사용자별 세션 워크스페이스
│   │   └── {user_id}/artifacts/  # pdf2img·img2text 중간 산출물 (page PNG·MD)
│   └── skills/
│       ├── pdf2img/              # PDF 페이지 → PNG (`scripts/pdf2img.py`)
│       └── img2text/             # 이미지 → Markdown (`scripts/batch_img2text.py`)
└── lambda-s3-event-manager/
    ├── lambda_function.py        # S3 `docs/` PDF 삭제 시 OpenSearch 벡터 정리
    └── requirements.txt
```

| 경로 | 역할 |
|------|------|
| [`application/server.py`](./application/server.py) | FastAPI + React SPA 서빙 |
| [`application/services/rag_service.py`](./application/services/rag_service.py) | PDF 업로드, `multimodal.sync_data_source()` 호출 |
| [`application/web/`](./application/web/) | React Agent UI (Skill/MCP/채팅/업로드) |
| [`application/multimodal.py`](./application/multimodal.py) | 문서 동기화·청킹·임베딩·S3 metadata 저장 |
| [`application/mcp_rag_opensearch.py`](./application/mcp_rag_opensearch.py) | k-NN + lexical 하이브리드 검색, parent/child reference |
| [`lambda-s3-event-manager/lambda_function.py`](./lambda-s3-event-manager/lambda_function.py) | `ObjectRemoved` 이벤트 → `metadata.json`의 `ids`로 벡터 삭제 |




## 빠른 시작

처음 사용할 때는 아래 순서를 따르면 됩니다. 인프라 세부 설정은 [installer.md](./installer.md)를 참고하세요.

| 단계 | 명령·작업 | 소요 시간(참고) |
| --- | --- | --- |
| 1 | `pip install -r requirements.txt` | 수 분 |
| 2 | `python3 installer.py` (OpenSearch 도메인 생성 포함) | **약 30~60분** (최초) |
| 3 | `./run_local.sh` (또는 `uvicorn application.server:app --port 8501`) | 프론트 빌드 포함 |
| 4 | UI에서 MCP **opensearch** 선택 → PDF 업로드 → 질문 | 문서·모델에 따라 수 분 |

> OpenSearch 도메인 생성이 끝나기 전에는 인덱싱·검색이 실패할 수 있습니다. installer 로그에서 `[n/m]` 단계 완료와 `application/config.json` 갱신을 확인하세요.





## 설치

### 사전 요구 사항

| 항목 | 설명 |
| --- | --- |
| Python | 3.x (Lambda는 3.12 기준) |
| AWS 자격 증명 | `aws configure` 또는 환경 변수 — S3, OpenSearch/ES, CloudFront, IAM, Lambda API 권한 |
| Python 패키지 | 프로젝트 루트에서 `pip install -r requirements.txt` |
| Amazon Bedrock | **멀티모달**(Claude 등) + **Titan Embed Text v2** 모델 액세스(리전: installer 기본 `us-west-2` 등) |
| PDF 처리 | `multimodal.py`가 필요 시 **pymupdf**를 pip로 설치 (MuPDF 기반 페이지 렌더링) |

Bedrock 모델이 활성화되지 않은 계정에서는 OCR·임베딩·Agent 답변이 실패합니다. 콘솔 **Model access**에서 사용할 모델을 허용한 뒤 진행하세요.

### 인프라 배포

프로젝트 루트에서 installer를 실행합니다.

```bash
python3 installer.py
```

installer는 다음 리소스를 생성·구성합니다.

- S3 버킷 (`docs/` 프리픽스)
- Amazon OpenSearch Service 관리형 도메인 (`rag-multimodal`)
- CloudFront 배포
- **lambda-s3-event-manager**: S3 `docs/` PDF **삭제** 시 `metadata/*.metadata.json`의 `ids`로 OpenSearch 벡터 삭제 (IAM 역할 포함)

설치가 끝나면 [`application/config.json`](./application/config.json)이 갱신됩니다. 앱은 이 파일의 `s3_bucket`, `managed_opensearch_url`, `sharing_url` 등을 읽습니다.

| `config.json` 필드(예) | 용도 |
| --- | --- |
| `s3_bucket`, `s3_docs_prefix` | PDF·markdown·metadata 저장 |
| `managed_opensearch_url` | 인덱싱·MCP 검색 |
| `sharing_url` | 원본 PDF CloudFront 링크 |
| `managed_opensearch_dashboards_url` | 인덱스·청크 확인 |

### OpenSearch Dashboards (브라우저 접속)

OpenSearch **Fine-grained access control(FGAC)** 을 활성화하여 브라우저에서 Dashboards에 로그인할 수 있습니다. installer.py로 설치시 입력한 admin의 password를 이용해 접속합니다. Dashboard에서 확인한 chunked document의 metadata는 아래와 같습니다. vector_field에는 embedding된 문서가 있어서 vector 검색시 활용됩니다. "text"에는 contextual embedding으로 얻은 parent chunk의 summary와 chunk의 원본 text가 있습니다. Metadata에는 문서 생성일, 생성자와 같은 정보를 추가할 수 있습니다.

<img width="894" height="646" alt="image" src="https://github.com/user-attachments/assets/56850f7f-8e74-45d7-ba5d-de697e227f0c" />


### 인프라 삭제

```bash
python3 uninstaller.py
```

## 애플리케이션 실행

인프라 배포와 `config.json` 생성이 끝난 뒤, FastAPI + React UI를 실행합니다.

```bash
# 프론트 빌드 후 uvicorn (포트 8501)
./run_local.sh
```

또는 수동으로:

```bash
cd application/web && npm install && npm run build && cd ../..
uvicorn application.server:app --host 0.0.0.0 --port 8501
```

개발 시 HMR:

```bash
uvicorn application.server:app --host 0.0.0.0 --port 8501
cd application/web && npm run dev   # http://localhost:5173  (/api → :8501 프록시)
```

브라우저에서 `http://localhost:8501` 로 접속한 뒤 User ID로 로컬 세션을 시작합니다. 사이드바에서 **모델**, **Skill**, **MCP**(기본 `opensearch`)를 선택합니다.

| 기능 | 이 프로젝트에서의 용도 |
| --- | --- |
| **RAG 업로드** | PDF 업로드 → `multimodal.sync_data_source()`로 OpenSearch 인덱싱 |
| **Agent** / **Agent (Chat)** | MCP **opensearch**로 인덱싱된 문서 검색·답변 (채팅 이력 유무 차이) |
| **이미지 첨부** | 채팅에 이미지 URL을 첨부해 멀티모달 분석 |

## 사용 방법

아래는 [실행 결과](#실행-결과)와 동일한 흐름을 단계별로 정리한 것입니다.

### 1. 문서 인덱싱 (RAG 업로드)

1. UI 사이드바/업로드에서 PDF 선택 (예: [`application/contents/global_ship_status.pdf`](./application/contents/global_ship_status.pdf))
2. 업로드가 완료되면 S3 저장 → 페이지 OCR → OpenSearch 적재가 진행됩니다 (페이지 수·모델에 따라 **수 분** 소요 가능)
3. 중간 산출물은 `application/.session_storage/{user_id}/artifacts/{문서이름}/`에 PNG·MD로 남을 수 있습니다

### 2. 질의 응답 (Agent)

1. **MCP 옵션**에서 **opensearch** 체크
2. 채팅 입력란에 질문 입력 (예: *「opensearch로 연료별 비중 향후전망을 검토하세요」*)
3. Agent가 OpenSearch MCP로 검색·grading 후 답변을 생성합니다
4. Debug 스트림이 켜져 있으면 도구 호출·참조 청크를 UI에서 확인할 수 있습니다

### 3. 문서 삭제 (OpenSearch 정리)

더 이상 쓰지 않는 PDF는 S3 콘솔 등에서 `docs/` 아래 객체를 삭제합니다. **lambda-s3-event-manager**가 `metadata/*.metadata.json`의 `ids`를 읽어 OpenSearch 벡터를 삭제합니다. 상세는 [동기화](#동기화) 절을 참고하세요.

## 실행 결과


"opensearch로 보일러 에러 코드에 대해 조사하세요."라고 입력후 결과를 보면 아래와 같이 retrieve tool을 이용하여 관련된 문서를 조회하고 결과를 얻을 수 있습니다.

<img width="918" height="661" alt="image" src="https://github.com/user-attachments/assets/7de00ecd-2da2-47c9-b556-9ca35ca23a82" />

아래는 업로드한 파일에서 그림에 대한 foundation model parser의 결과를 보여집니다. 

<img width="478" height="384" alt="image" src="https://github.com/user-attachments/assets/dd5b040f-dafb-43dd-a083-ee6d3daef758" />

이때 추출된 markdown 파일은 아래와 같습니다.

```text
### 📊 도표 2: 미국의 보호무역 정책 도입 이후 무역적자 폭 오히려 확대

**[이중 축 꺾은선 그래프 — 2000~2025년경]**

- **Y축(좌)**: 미국 무역수지 (억 달러)
- **Y축(우)**: 경상수지 / GDP 비율 (%)
- **파란선(좌축)**: 미국 무역수지
- **초록선(우축)**: 경상수지 / GDP 비율

**주요 관찰 내용:**

- **트럼프 1기(분홍색 음영 구간)**: 보호무역 정책(고율 관세) 도입에도 불구하고 무역적자가 오히려 확대되는 흐름
- **바이든 행정부(노란색 음영 구간)**: 트럼프 1기 관세를 유지했음에도 무역적자는 지속 확대되어 **약 -120~-140억 달러** 수준까지 악화
- 경상수지/GDP 비율도 동 기간 **-5~-6%대**까지 하락
- 이는 고율 관세가 무역적자 축소라는 본래 정책 목표를 달성하지 못했음을 시각적으로 명확히 보여줌
```

이 내용과 관련하여 "미국의 보호무역 정책의 결과를 트럼프와 바이든을 비교하여 설명하세요." 라고 질문합니다.

<img width="920" alt="image" src="https://github.com/user-attachments/assets/92c75b25-bfde-4c24-a411-f7b50e40935b" />

<img width="920" alt="image" src="https://github.com/user-attachments/assets/5b81e9e6-970b-4ffa-891b-d88baadc4e75" />



## 관련 문서

| 문서 | 내용 |
| --- | --- |
| [installer.md](./installer.md) | `installer.py` 단계별 리소스·`config.json` 필드·소요 시간 |
| [AWS OpenSearch Managed vs Serverless](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/serverless-comparison.html) | 배포 모델 비교 (본 프로젝트는 **Managed Domain**) |
| [Github — rag-multimodal](https://github.com/kyopark2014/rag-multimodal) | 소스 저장소 |

### Context Window Management

긴 대화·거대 도구 결과(문서 fetch 등)를 처리하기 위하여 [runtime_agent/langgraph/langgraph_agent.py](./application/langgraph_agent.py)는 **두 계층**으로 컨텍스트를 관리합니다. 도구 출력 크기를 제한하고, 토큰이 임계치 이상이면 Codex처럼 compaction을 수행합니다. checkpointer·UI의 전체 대화는 유지하고, **모델에 넣는 입력만** 줄입니다.

```text
call_model 파이프라인
  sanitize (Bedrock용)
    → Tool Result Cap          # Codex: ~10k tok, head+tail
    → thinking sanitize
    → Codex Compaction         # 토큰 90% 임계치 + handoff 요약
    → system + messages → LLM
```

| 계층 | 역할 | 기준 |
|------|------|------|
| **Tool Result Cap** | 개별 도구 출력 크기 억제 | **~10k tokens**, head+tail middle truncate, **LLM 요약 없음** |
| **Conversation Compaction** | 대화가 길어질 때 오래된 구간을 handoff 요약으로 접기 | tokens (window의 90%), Codex local 스타일 |

#### Tool Result Cap (Codex local)

Compaction만으로는 **한 턴 안의 거대 `ToolMessage`**(예: `web_fetch`의 `get_raw_text`, MCP 조회 JSON)를 막지 못합니다. OpenAI Codex와 같이 **토큰 예산 + 가운데 truncate(head+tail)** 로 자릅니다. **LLM으로 도구 결과를 요약하지 않습니다.**

참고: [Codex truncate.rs](https://github.com/openai/codex/blob/main/codex-rs/utils/string/src/truncate.rs), 기본 `tool_output_token_limit` ≈ 10,000 tokens.

**기본값**

| 항목 | 상수 | 값 |
|------|------|-----|
| 도구 결과 1개 | `TOOL_RESULT_MAX_TOKENS` | **10,000** tokens |
| 토큰 추정 | `approx_tokens_from_text` | UTF-8 bytes / 4 |
| 자르기 | `truncate_middle_with_token_budget` | head 50% + tail 50%, 가운데 삭제 |
| 턴 합산 budget | (없음) | Codex와 같이 **결과마다 독립** cap |

**초과 시 형태**

```text
Warning: truncated tool output (original token count: N)
<head>…M tokens truncated…<tail>
```

마커/`Warning` 헤더는 retained text 예산 바깥에 붙습니다(Codex와 동일).

**삽입 위치**

1. **`_action_node`** — `ToolNode.ainvoke` 직후, state/checkpointer에 넣기 **전** (`_cap_tool_node_result`)
2. **`call_model`** — Bedrock용 메시지 정규화 후 `cap_tool_messages` 재적용 (옛 체크포인트 방어)

UI/SSE의 `truncate_for_stream`(약 8k)과 **별개**입니다. `tool_call_id`는 유지됩니다.

```python
# runtime_agent/langgraph/langgraph_agent.py
TOOL_RESULT_MAX_TOKENS = 10_000

def truncate_middle_with_token_budget(content, *, max_tokens=10_000) -> str: ...
def cap_tool_messages(messages, *, per_result_max_tokens=10_000) -> list: ...
def _cap_tool_node_result(result) -> dict: ...
```

단위 테스트: [runtime_agent/langgraph/test_tool_result_cap.py](./application/test_tool_result_cap.py)  
(head+tail 보존, 결과별 독립 cap, 요약 헬퍼 부재, 뒤 턴 본문 보존)

#### Conversation Compaction (Codex local)

OpenAI Codex **로컬** compaction을 LangGraph/`call_model`에 맞게 이식했습니다. 대화가 모델 context window의 **약 90%**에 이르면 오래된 구간을 handoff 요약으로 접고, 최근 사용자 발화와 **현재 턴**만 자세히 남깁니다.

참고 모델: [Codex Book — Compaction](https://xjli1972.github.io/the-codex-book-public/ch08-compaction.html), [codex compact.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/compact.rs)

**기본값**

| 항목 | 상수 | 값 |
|------|------|-----|
| 트리거 | `COMPACTION_TRIGGER_FRACTION` | context window의 **90%** |
| Hard cap | `COMPACTION_HARD_FRACTION` | **95%** (초과 시 retain user 예산 축소) |
| 최근 user 유지 | `COMPACTION_RETAIN_USER_TOKENS` | **20,000** tokens (newest-first) |
| 토큰 추정 | `approx_tokens_from_text` | UTF-8 bytes / 4 (Codex `APPROX_BYTES_PER_TOKEN`) |
| 요약 목표 | `COMPACTION_SUMMARY_TARGET_CHARS` | **8,000** chars |
| 기본 window | `COMPACTION_DEFAULT_CONTEXT_WINDOW` | **200,000** |

`get_model_context_window(model_id, model_type)`가 모델별로 window를 고릅니다. 예: Claude 1M급 ID → 1,000,000, OpenAI/GPT → 272,000, Nova/Ergo → 300,000, 그 외 → 200,000.

**State 필드** (모델 입력용 메타; UI 메시지 삭제 아님)

| 필드 | 의미 |
|------|------|
| `conversation_summary` | 지금까지 접힌 구간의 handoff 요약 텍스트 |
| `conversation_summary_through` | `messages`에서 이미 요약에 포함된 선두 인덱스 (증분 요약용) |

**모델 입력 레이아웃 (compaction 후)**

1. `[conversation summary]` — Codex식 checkpoint (Progress/Decisions, Constraints, Next steps, Critical data)
2. 최근 **HumanMessage**들 — ≤20k tokens, newest-first. 오래된 assistant/tool 본문은 verbatim으로 두지 않고 요약에 흡수
3. **마지막 HumanMessage → 끝까지** (`current_turn_tail`) — 해당 턴의 `AIMessage` / `ToolMessage` 쌍을 **그대로** 유지

3번은 Codex 원본(최근 user만 유지)과 다른 **필수 적응**입니다. Bedrock/LangGraph는 미해결 `tool_calls`↔`ToolMessage` 쌍이 필요하므로, 방금 받은 `use-context` 등 현재 턴 도구 결과를 요약만으로 대체하면 API 오류나 “본문을 못 봤다” 응답이 납니다.

**동작 단계**

1. `estimate_model_input_tokens` — 가능하면 최근 `AIMessage.usage_metadata`를 앵커로 쓰고, 그 이후 메시지만 bytes/4로 가산. 없으면 summary + uncovered tail을 bytes/4로 추정.
2. `tokens <= 90% * window` — 추가 compact 없이, 이미 요약이 있으면 `summary + retained users + tail` 뷰 유지.
3. 초과 시 — `conversation_summary_through`부터 **마지막 Human 직전**까지를 `summarize_conversation_segment`로 증분 요약.
4. `_retain_recent_user_messages` — 마지막 Human 이전의 실제 사용자 발화를 newest-first로 최대 20k tokens 복원.
5. `through`를 마지막 Human 인덱스로 갱신해 다음 호출에서 같은 구간을 재요약하지 않음.
6. 요약 실패 시 — 새 summary 없이 retained users + current-turn tail만 유지 (fallback).
7. 뷰가 95% hard cap을 넘으면 retain user 예산을 줄여 재구성.

```python
# runtime_agent/langgraph/langgraph_agent.py
COMPACTION_TRIGGER_FRACTION = 0.90
COMPACTION_HARD_FRACTION = 0.95
COMPACTION_RETAIN_USER_TOKENS = 20_000

def approx_tokens_from_text(text) -> int: ...
def get_model_context_window(model_id=None, model_type=None) -> int: ...
def estimate_model_input_tokens(messages, *, prior_summary="", prior_through=0) -> int: ...
def compact_messages_for_model(messages, *, prior_summary="", prior_through=0, context_window=...) -> tuple[list, str, int]: ...
def summarize_conversation_segment(messages, *, prior_summary="", target_chars=...) -> str | None: ...
```

단위 테스트: [runtime_agent/langgraph/test_conversation_compaction.py](./application/test_conversation_compaction.py)  
(트리거 미달 no-op, current-turn tool pair 보존, 증분 요약, fallback, retain user 예산, window 분기)

**Session Storage와의 관계**

- checkpointer(SQLite)에는 **전체 대화 이력**이 남습니다. Codex처럼 `replace_compacted_history`로 UI/롤아웃을 물리 교체하지 않습니다.
- compaction·cap은 LLM 컨텍스트 관리용이며, 화면 타임라인의 tool 결과 표시와는 별개입니다(SSE는 별도 truncate).

**CloudWatch 로그 키워드**

| 로그 | 의미 |
|------|------|
| `tool result truncated (codex middle):` | Tool Result Cap (head+tail) 적용 |
| `compacted conversation (codex-local):` | 대화 요약 성공 후 모델 뷰 재구성 |
| `compaction fallback without new summary (codex-local):` | 대화 요약 실패, users+tail만 유지 |

#### 두 계층의 관계 / 업계 대비

| 보호 | 무엇을 줄이는가 | 무엇을 못 막는가 |
|------|-----------------|------------------|
| Tool Result Cap (Codex middle) | **개별** tool 결과 크기 (~10k tok) | 오래된 대화 턴 자체 |
| Conversation Compaction | 오래된 **대화** (요약 + 최근 user) | 한 턴 안의 거대 tool 결과 |

**정상 구성 = Tool Result Cap + Codex Compaction.** 둘 다 `call_model` 경로에서 순서대로 동작합니다. 도구 결과에는 LLM 요약을 쓰지 않고, 대화가 길어질 때만 compaction 요약을 씁니다.

| | Codex (참고) | rag-multimodal (현재) |
|--|--------------|---------------------|
| 대화 압축 트리거 | window **90%** tokens | 동일 |
| 대화 압축 후 유지 | 최근 user ≤20k tok + summary | 동일 + **current-turn tail** (Bedrock용) |
| Tool 출력 | ~10k tok, **head+tail**, 요약 없음 | **동일** |
| History | compaction 시 세션 history 교체 가능 | checkpointer/UI **유지**, 모델 뷰만 압축 |
