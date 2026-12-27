# PLE Apex Engineering Harness

Arnés autónomo de ingeniería física diseñado para la competencia **Google – Agent Harness on Physical-Engineering's Last Exam (PLE)** en Kaggle (`$400,000` en premios).

## Arquitectura y Ventajas Competitivas

1. **Bloqueo de documentos rectores y filtrado de distractores**: Cada tarea inicia con un reconocimiento automático del contenedor (`/app`, extensiones, librerías instaladas y servidores MCP) y un registro estructurado en `/tmp/eng_register.md` para separar normas vigentes de revisiones obsoletas.
2. **Cálculo determinista y optimización en Python**: Fuerza el uso de `numpy`, `scipy`, `openpyxl`, `pdfplumber`, `ezdxf` e `ifcopenshell` para evitar errores de unidades o matemática mental y optimizar costos hacia la cota inferior ($O' \to 1$).
3. **Auditoría independiente de restricciones duras ($G = 1$)**: Antes de cerrar la tarea (`finish_task`), ejecuta una verificación en disco (`verify_deliverables`) y una ronda de auditoría de restricciones duras y errores de fórmulas (`#REF!`, `#VALUE!`, `#NAME?`).
4. **Frontera Pareto rendimiento-costo**: Usa la API nativa de Anthropic con *streaming* y *prompt caching* explícito (`cache_control: ephemeral` en 4 puntos) para `google-cloud/claude-opus-5-5`, además de compactación automática de contexto y respaldo OpenAI-compatible para modelos Gemini (`google-cloud/gemini-4-argon`, `google-cloud/gemini-4-neon`, etc.).
5. **Protocolo PLE v1 completo**: Implementa `taskbridge.py` (`exec`, `read_file`, `write_file` en bloques, `http`, `usage`, `log`, `cancel`) y un cliente MCP Streamable HTTP (`mcp_client.py`).

## Cómo probarlo y enviarlo

1. Descomprime este repositorio junto a tu clon de `google-research/ple` e inicializa Git:
   ```bash
   git init -q && git add -A && git commit -m "Initial apex-eng-harness"
   ```
2. Desde la raíz de `google-research/ple`, valida el arnés con el kit oficial:
   ```bash
   uv run python -m kit check ../ple-apex-harness --cancel-test
   ```
3. Ejecuta las 29 tareas públicas del dev set para generar `artifacts/`:
   ```bash
   uv run python eval/run.py ../ple-apex-harness
   uv run python -m kit artifacts ../ple-apex-harness
   ```
4. Haz commit de todo (incluyendo `artifacts/`), súbelo a GitHub y envía el SHA de 40 caracteres junto con tu Kaggle Writeup antes del **5 de enero de 2027**.
