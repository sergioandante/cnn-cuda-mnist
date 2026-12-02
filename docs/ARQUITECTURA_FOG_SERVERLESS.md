# Propuesta de arquitectura: Fog + Serverless para visión por computadora

Base analizada: <https://github.com/AntonyAroni/fog-serverless-computer-vision>
Marcos de diseño: AWS Well-Architected, AWS Academy Cloud Architecting y pirámide de pruebas en CI/CD.
IaC: AWS SAM. Equipo: 5 personas, cada una en su rama.

---

## 1. Diagnóstico del repositorio actual

Hoy el sistema es un prototipo que funciona de punta a punta:

```
Android (CameraX, JPEG 640x480, ~1.25 FPS)
  → Fog Gateway (FastAPI + YOLOv8n, debounce 4 s, heartbeat 60 s)
    → API Gateway HTTP → Lambda `fog-events-handler` → DynamoDB `fog_detections`
```

Lo bueno, que conviene conservar:

- El filtrado en el fog (`event_filter.py`) ya evita invocaciones: en el peor caso se envían 900 eventos/h por dispositivo, frente a 4 500 frames/h.
- Hay métricas propias en `/metrics` (invocaciones evitadas, reducción de ancho de banda).
- Hay un buffer de reintentos si falla la nube.
- El backend es 100 % administrado (NoOps) y DynamoDB está en modo on-demand.

Brechas que la nueva arquitectura debe cerrar:

| # | Hallazgo | Dónde | Riesgo |
|---|----------|-------|--------|
| 1 | Recursos creados a mano en la consola, sin IaC | `cloud_aws/README.md` | No reproducible, sin entornos dev/prod |
| 2 | API pública sin autenticación y con CORS `*` | `lambda_function.py` | Cualquiera puede escribir o leer eventos |
| 3 | URL del API y ID de cuenta escritos en el código y los README | `config.py`, READMEs | Fuga de información y acoplamiento |
| 4 | Una sola Lambda atiende `GET` y `POST`, con `Scan` sin filtro | `lambda_function.py` | Permisos amplios y costo creciente |
| 5 | Buffer de reintentos solo en memoria (200 eventos) | `aws_client.py` | Se pierden eventos si el gateway se reinicia |
| 6 | El campo `s3_key` existe, pero no hay bucket ni flujo de snapshots | `lambda_function.py` | Sin evidencia visual de los eventos |
| 7 | Sin TTL ni índice secundario en DynamoDB | tabla `fog_detections` | Crecimiento sin control, consultas limitadas |
| 8 | Sin pruebas automatizadas (solo `test_local.py` manual) | `fog_gateway/` | Cada cambio es un riesgo |
| 9 | Sin CI/CD, sin observabilidad (alarmas, trazas) | repo completo | Fallas silenciosas |
| 10 | Rutas locales (`/home/antony/...`) en los README | READMEs | Poca portabilidad para el equipo |

---

## 2. Arquitectura objetivo

Principio rector: **procesar lo más cerca posible de la fuente y enviar a la nube solo lo que aporta valor**.

```mermaid
flowchart LR
  subgraph EDGE["Capa Edge"]
    A["App Android\nCameraX + Kotlin\nfiltro de movimiento"]
  end

  subgraph FOG["Capa Fog (laptop / mini-PC)"]
    G["Fog Gateway\nFastAPI + YOLOv8n (ONNX)"]
    F["Filtro de eventos\ndebounce + heartbeat"]
    Q[("Cola local persistente\nSQLite")]
    G --> F --> Q
  end

  subgraph CLOUD["Capa Cloud Serverless (us-east-1)"]
    AUTH["Cognito\nclient credentials (JWT)"]
    APIGW["API Gateway HTTP API\n+ WAF + throttling"]
    ING["Lambda ingest\nvalida el evento"]
    SQS[("SQS eventos\n+ DLQ")]
    WR["Lambda writer\nbatch a DynamoDB"]
    DDB[("DynamoDB\nPK device_id, SK timestamp\nGSI por label, TTL")]
    S3[("S3 snapshots\ncifrado + lifecycle")]
    SF["Step Functions\nsegunda opinión"]
    REK["Rekognition\n(solo baja confianza)"]
    RD["Lambda read\nGET /events (Query)"]
    SNS["SNS alertas"]
    CW["CloudWatch + X-Ray\nalarmas y dashboard"]
    CF["CloudFront + S3\ndashboard web"]
  end

  A -- "JPEG por Wi-Fi local" --> G
  Q -- "eventos filtrados (HTTPS)" --> APIGW
  G -. "token" .-> AUTH
  AUTH -. "JWT" .-> APIGW
  APIGW --> ING --> SQS --> WR --> DDB
  G -- "URL prefirmada" --> S3
  SQS -. "low_confidence" .-> SF --> REK --> DDB
  DDB -- "Streams" --> SNS
  APIGW --> RD --> DDB
  CF --> APIGW
  ING & WR & RD & SF -.-> CW
```

### 2.1 Qué cambia por capa

**Edge (Android)**
- Se mantiene CameraX y la compresión JPEG.
- Se añade un filtro de movimiento simple (diferencia de frames) para no enviar frames idénticos al fog.
- Se lee la URL del fog desde ajustes, no desde código.

**Fog (gateway)**
- Se exporta YOLOv8n a ONNX para bajar latencia en CPU.
- El buffer de reintentos pasa a una **cola SQLite** persistente: sobrevive a reinicios y a cortes de internet.
- Se autentica con Cognito (flujo `client_credentials`) y renueva el token antes de que expire.
- Para eventos con imagen, pide una URL prefirmada y sube el recorte a S3. La Lambda ya admite `s3_key`.
- `/metrics` se publica también como métricas personalizadas de CloudWatch.

**Cloud (serverless)**
- Se separa **ingesta** y **escritura** con SQS. Esto desacopla el fog de la base de datos y absorbe ráfagas.
- Cada Lambda tiene un rol de **mínimo privilegio**: la de lectura solo hace `Query`, y la de escritura solo `PutItem`.
- Se elimina el `Scan` y se añade un índice secundario por `label` y fecha.
- Se activa TTL para expirar eventos viejos, por ejemplo a los 90 días.
- Los eventos de baja confianza van por Step Functions a Rekognition como segunda opinión. Así se paga por análisis solo en los casos dudosos.

### 2.2 Flujo de un evento

```mermaid
sequenceDiagram
  autonumber
  participant E as Android
  participant G as Fog Gateway
  participant C as Cognito
  participant A as API Gateway
  participant S as SQS
  participant W as Lambda writer
  participant D as DynamoDB

  E->>G: POST /infer (JPEG)
  G->>G: YOLOv8n + filtro (debounce / heartbeat)
  alt escena sin cambios
    G-->>E: detecciones (no se envía a la nube)
  else cambio de estado
    G->>C: token (si venció)
    C-->>G: JWT
    G->>A: POST /events + JWT
    A->>S: mensaje validado
    A-->>G: 202 Accepted
    S->>W: lote de mensajes
    W->>D: PutItem
    G-->>E: detecciones + forwarded_to_aws=true
  end
```

### 2.3 Fog frente a nube: qué decide cada capa

| Decisión | Edge | Fog | Cloud |
|----------|:----:|:---:|:-----:|
| Descartar frames sin movimiento | ✅ | | |
| Inferencia de objetos (YOLO) | | ✅ | |
| Debounce, heartbeat, cambio de estado | | ✅ | |
| Segunda opinión en casos dudosos | | | ✅ |
| Persistencia, consulta histórica, alertas | | | ✅ |
| Funcionamiento sin internet | ✅ | ✅ (cola local) | |

---

## 3. AWS Well-Architected: los 6 pilares aplicados

| Pilar | Hoy | Propuesta |
|-------|-----|-----------|
| **Excelencia operativa** | Despliegue manual | SAM + pipeline, entornos `dev`/`staging`/`prod`, runbooks, dashboard de CloudWatch |
| **Seguridad** | API abierta, CORS `*` | JWT con Cognito, WAF, roles de mínimo privilegio, cifrado en S3/DynamoDB, secretos en SSM/Secrets Manager, CORS restringido |
| **Fiabilidad** | Buffer en memoria | Cola SQLite en el fog, SQS + DLQ, reintentos con backoff, PITR en DynamoDB, alarmas |
| **Eficiencia de rendimiento** | YOLO PyTorch en CPU | ONNX, procesamiento por lotes en el writer, Lambda con memoria ajustada (power tuning) |
| **Optimización de costos** | Ya es on-demand | TTL, lifecycle en S3, Rekognition solo en baja confianza, límites de throttling, alarmas de presupuesto |
| **Sostenibilidad** | Filtrado en el fog | Se mantiene: menos tráfico y menos invocaciones. Se mide con la métrica `invocations_avoided_pct` |

---

## 4. Pipeline CI/CD con pirámide de pruebas

La pirámide define cuántas pruebas hay en cada nivel y cuándo se ejecutan. Lo más barato corre en cada commit, y lo más caro corre menos veces.

```mermaid
flowchart TB
  subgraph PIR["Pirámide de pruebas"]
    direction TB
    E2E["E2E (~10%)\nstack staging real + Android emulado"]
    INT["Integración (~20%)\nSAM local, moto, FastAPI TestClient"]
    UNIT["Unitarias (~70%)\nfiltro de eventos, validación, Kotlin"]
    STATIC["Base: análisis estático\nruff, bandit, cfn-lint, ktlint, trivy"]
    E2E --- INT --- UNIT --- STATIC
  end
```

| Nivel | Qué se prueba | Herramienta | Cuándo corre |
|-------|---------------|-------------|--------------|
| Estático | Estilo, vulnerabilidades, plantillas SAM | `ruff`, `bandit`, `cfn-lint`, `ktlint`, `trivy` | Cada push |
| Unitario | `FogEventFilter` (debounce, heartbeat, `scene_cleared`), validación de la Lambda, cliente AWS con cola | `pytest`, `moto`, JUnit | Cada push |
| Integración | Gateway con detector falso; Lambda + SQS + DynamoDB simulados; contrato OpenAPI | `pytest`, `sam local`, `schemathesis` | Cada pull request |
| E2E | `test_local.py` contra un stack `staging` real; evento visible en `GET /events` | `pytest` + AWS real | Merge a `main` |

### Etapas del pipeline (GitHub Actions con OIDC, sin claves estáticas)

```mermaid
flowchart LR
  PR["Pull request"] --> S1["Estático"] --> S2["Unitarias"] --> S3["Integración\nsam local"]
  S3 --> M{"Merge a main"}
  M --> D1["sam deploy staging"] --> E["Pruebas E2E"]
  E --> AP{"Aprobación manual"}
  AP --> D2["sam deploy prod\ncanary 10 % / 5 min"]
  D2 --> R["Alarma CloudWatch\n¿rollback automático?"]
```

Reglas del flujo de trabajo:

- Trabajo en ramas cortas desde `main`, con pull request obligatorio y al menos una revisión de otra persona.
- El despliegue a producción usa `AutoPublishAlias` + `DeploymentPreference` de SAM (CodeDeploy). Si una alarma salta durante el canary, vuelve a la versión anterior.
- Autenticación de GitHub hacia AWS por **rol OIDC**, sin guardar claves de acceso en el repositorio.

---

## 5. Estructura propuesta del repositorio

```
.
├── edge_android/            # app Kotlin
├── fog_gateway/             # FastAPI + YOLO + cola SQLite
│   └── tests/
├── cloud_aws/
│   ├── template.yaml        # SAM: API, Lambdas, SQS, DynamoDB, S3, Cognito, alarmas
│   ├── samconfig.toml       # entornos dev / staging / prod
│   ├── functions/{ingest,writer,read}/
│   └── tests/
├── contracts/openapi.yaml   # contrato único del API (fuente de verdad)
├── docs/                    # arquitectura, runbooks, decisiones (ADR)
└── .github/workflows/       # ci.yml, deploy-staging.yml, deploy-prod.yml
```

El archivo `contracts/openapi.yaml` es lo primero que se acuerda entre las cinco personas, porque evita bloqueos mutuos.

---

## 6. Reparto del equipo por módulo de AWS Academy Cloud Architecting

Cada persona es responsable de uno o dos módulos del curso y los aplica a todo el sistema.

| Persona | Módulos del curso | Qué construye | Rama |
|---------|-------------------|---------------|------|
| **P1: Datos** | M2 Almacenamiento · M9 Caché de contenido | Modelo de DynamoDB (GSI, TTL, PITR), bucket S3 de snapshots con lifecycle y cifrado, subida con URL prefirmada, dashboard en S3 + CloudFront | `feat/m02-m09-datos` |
| **P2: Seguridad y redes** | M4 Redes · M5 Conexión de redes · M6 Acceso de usuarios y aplicaciones | Cognito (client credentials), autorizador JWT, WAF, throttling, roles IAM de mínimo privilegio, CORS restringido, secretos en SSM, TLS | `feat/m04-m06-seguridad` |
| **P3: Serverless y desacoplamiento** | M3 Cómputo · M10 Arquitecturas desacopladas · M11 Microservicios y serverless | Separar Lambdas ingest / writer / read, SQS + DLQ, Step Functions + Rekognition para baja confianza, SNS para alertas, ajuste de memoria | `feat/m03-m10-m11-serverless` |
| **P4: Automatización** | M8 Automatización de la arquitectura | Plantilla SAM completa, `samconfig.toml`, workflows de GitHub Actions, OIDC, pirámide de pruebas, canary y rollback | `feat/m08-iac-cicd` |
| **P5: Resiliencia, fog y edge** | M7 Elasticidad, alta disponibilidad y monitoreo · M12 Recuperación ante desastres | Cola SQLite y ONNX en el fog, filtro de movimiento en Android, CloudWatch + X-Ray + alarmas, dashboard, runbooks y pruebas de caos (corte de internet) | `feat/m07-m12-resiliencia-fog` |

Los módulos M1 (introducción) y M13 (integración final) los hace todo el equipo juntos en la última fase.

### Dependencias entre ramas

```mermaid
flowchart LR
  P4["P4: SAM base y CI"] --> P1["P1: tabla + bucket"]
  P4 --> P3["P3: Lambdas + SQS"]
  P4 --> P2["P2: Cognito + WAF"]
  P2 --> P5["P5: fog con token"]
  P3 --> P5
  P1 --> P3
  P1 & P2 & P3 & P5 --> INT["Integración final (M13)"]
```

Orden sugerido:

1. **Fase 0 (todos):** acordar `contracts/openapi.yaml`, la convención de ramas y el entorno `dev`.
2. **Fase 1:** P4 deja listo el esqueleto SAM y el CI de análisis estático. Mientras tanto, los demás desarrollan contra el contrato.
3. **Fase 2 (en paralelo):** P1, P2, P3 y P5 trabajan en sus ramas y abren pull requests pequeños.
4. **Fase 3:** integración en `staging`, pruebas E2E y prueba de recuperación (cortar internet, reiniciar el gateway).
5. **Fase 4:** despliegue canary a `prod` y retrospectiva.

Para evitar conflictos de código, cada persona toca carpetas distintas: P1 `cloud_aws/` (tabla y bucket), P2 `cloud_aws/` (auth), P3 `cloud_aws/functions/`, P4 `.github/`, P5 `fog_gateway/` y `edge_android/`. Si dos personas necesitan editar `template.yaml`, conviene dividirla en plantillas anidadas (`data.yaml`, `auth.yaml`, `compute.yaml`).

---

## 7. Criterios de éxito (para el informe)

- **Invocaciones evitadas:** ≥ 95 % de los frames no llegan a la nube (`invocations_avoided_pct`).
- **Reducción de ancho de banda:** ≥ 99 % frente a enviar los JPEG completos.
- **Latencia en el fog:** medida y comparada antes y después de pasar a ONNX.
- **Tolerancia a fallos:** 0 eventos perdidos tras cortar internet 10 minutos y reiniciar el gateway.
- **Seguridad:** el API responde `401` sin token, y los roles no tienen permisos comodín.
- **Despliegue:** un `sam deploy` crea todo desde cero, y un rollback automático se activa ante una alarma.

Estos umbrales son propuestas de partida. Conviene validarlos con mediciones reales antes de fijarlos en el informe.

---

## 8. Riesgos y decisiones abiertas

- **Licencia de Ultralytics (AGPL-3.0):** YOLOv8 es AGPL. Para un trabajo académico no hay problema, pero conviene anotarlo si el proyecto se publica o se comercializa.
- **Cuenta de AWS Academy Learner Lab:** suele limitar la creación de roles IAM, Cognito y OIDC. Hay que verificar qué servicios están permitidos antes de comprometer el diseño.
- **Cognito frente a una clave compartida:** Cognito es más correcto, pero si el laboratorio lo bloquea, la alternativa es un autorizador Lambda con un secreto en SSM.
- **Rekognition:** es opcional. Si el costo o los permisos son un problema, la segunda opinión puede quedar fuera de la primera entrega.
