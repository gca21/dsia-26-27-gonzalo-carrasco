# Guion de exposición · Orbit Watch

La presentación tiene cuatro diapositivas de contenido y dura aproximadamente **6:00**, incluida la demo en vivo.

## Problema · 1:05

“El SATCAT recoge información de objetos espaciales, pero hay registros cuyo tipo aparece como UNKNOWN o TBA. Antes de aplicar un modelo hay que tratar fechas, rangos y categorías inconsistentes. Y no basta con entrenar: necesitamos comprobar la calidad de datos y el rendimiento, y luego poner el resultado a disposición del usuario. En la ejecución registrada se recibieron 71.305 filas: 69.196 pasaron la validación y 2.109 se apartaron.”

## Solución · 1:10

“Orbit Watch une monitorización y producto. El dashboard muestra el estado del servicio, sus artefactos y métricas; también permite enviar datos orbitales y obtener una predicción sin reentrenar. Las categorías proceden del vocabulario aprendido y el backend las valida. La explicación generativa es opcional: el modelo local predice y Groq, si está configurado, solo explica. Si la llamada falla, no se pierde la clasificación.”

## Tecnología · 1:15

“Los datos llegan desde Space-Track o un CSV local. pandas y SatellitesValidator preparan fechas, rangos y duplicados. scikit-learn integra el preprocesamiento con un Random Forest de cien árboles, de modo que se reutiliza el mismo pipeline en inferencia. En el conjunto de prueba registrado, accuracy fue 90,6% y F1 macro 85,8%; la línea base DummyClassifier, que siempre elige la clase más frecuente, obtuvo 22,1%. La partición agrupa por evento de lanzamiento para reducir fuga de información. Hay 89 pruebas automatizadas y GitHub Actions ejecuta CI.”

## Pipeline · 2:30 (incluye demo en vivo de 2:00)

Primero sigue el esquema: ingesta → validación y control de calidad → entrenamiento y control de F1 → predicción de UNKNOWN/TBA → artefactos → API → dashboard. La explicación IA se conecta como paso opcional y no cambia la predicción.

Abre `http://127.0.0.1:8765/`. Si hace falta arrancar el servicio, desde `proyecto/` ejecuta `python -m satellites.web --output-dir output --port 8765`; comprueba que `output/` contiene los artefactos.

- **0:00–0:25:** enseña salud del servicio y artefactos disponibles.
- **0:25–1:35:** en “Predicción bajo demanda”, usa los valores cargados o lanzamiento `2020-05-01`, perigeo `540`, apogeo `550`, periodo `95` e inclinación `53`. Pulsa “Clasificar objeto” y comenta la clase y las probabilidades del modelo local.
- **1:35–2:00:** si Groq está listo, solicita una explicación; de lo contrario, deja la casilla apagada y señala las explicaciones guardadas. No dependas de la llamada externa para completar la demo.

“En conjunto, cada ejecución produce salidas inspeccionables, la API sirve el modelo ya entrenado y el dashboard hace visible el flujo de extremo a extremo. Los números corresponden a la ejecución registrada en `output/metrics.json` el 12-11-2026 y pueden variar al actualizar el catálogo. Fuente de datos: Space-Track SATCAT; uso de GitHub Copilot documentado en `AI_USAGE.md`.”
