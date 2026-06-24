# Tres en Raya contra una red neuronal (TensorFlow.js)

Aplicación que juega **tres en raya (tic-tac-toe)** contra un competidor humano usando el
**modelo pre-entrenado del libro *Learn TensorFlow.js* (Gant Laborde), capítulo 5**.

Tal como pide la consigna, la IA **no** usa minimax ni ningún algoritmo de internet: usa
exactamente el método del libro, es decir, una **red neuronal entrenada** que recibe el
estado del tablero y devuelve la mejor jugada.

## Cómo ejecutarlo

El modelo se carga con `tf.loadLayersModel()`, que descarga los archivos del modelo por
HTTP. Por eso **no alcanza con abrir el `index.html` haciendo doble clic** (el navegador
bloquea el `fetch` sobre `file://`). Hay que levantar un servidor local:

```bash
# Parado en la carpeta del proyecto:
python3 -m http.server 8000
```

Después abrí en el navegador: **http://localhost:8000**

(Si no tenés Python, sirve cualquier servidor estático, por ejemplo `npx serve`.)

## Cómo se juega

- La **IA (✕)** abre la partida.
- Vos sos **◯**: hacés clic en una casilla vacía para jugar.
- Sobre las casillas vacías se muestra la **confianza** de la IA (la probabilidad que la red
  le asigna a esa jugada) antes de que decida.

## El método del libro (lo importante para la defensa)

El modelo es una red densa con esta arquitectura:

| Capa | Neuronas | Activación |
|------|----------|------------|
| Entrada | 9 (el tablero) | — |
| Oculta 1 | 64 | ReLU |
| Oculta 2 | 64 | ReLU |
| Salida | 9 (una por casilla) | Softmax |

### Codificación del tablero

Cada una de las 9 casillas se representa con un número:

| Valor | Significado |
|-------|-------------|
| `1`  | ficha de la IA (✕) |
| `-1` | ficha del humano (◯) |
| `0`  | casilla vacía |

### Cómo decide la IA

```javascript
// 1) El tablero (9 valores) entra al modelo
const input  = tf.tensor([board]);        // forma [1, 9]
const output = model.predict(input);      // forma [1, 9] (softmax)
const probs  = Array.from(output.dataSync());

// 2) Se elige la casilla VACÍA con mayor probabilidad
let best = -1, bestP = -Infinity;
for (let i = 0; i < 9; i++) {
  if (board[i] === 0 && probs[i] > bestP) { bestP = probs[i]; best = i; }
}
// best = índice (0-8) donde juega la IA
```

La salida `softmax` da una probabilidad por casilla; la IA juega la casilla **libre** más
probable. (Filtrar las casillas ocupadas es necesario para que nunca intente una jugada
ilegal; no cambia el método, solo descarta posiciones ya usadas.)

### ¿Por qué la IA juega primero?

El modelo fue entrenado como **jugador 1**, asumiendo que abre la partida. Manteniendo ese
orden, la red ve tableros del tipo que aprendió y juega fuerte (en pruebas internas gana
~94% contra un rival aleatorio y ~80% contra uno que bloquea y remata). Si el humano abriera,
la red recibiría estados que no vio en el entrenamiento y jugaría peor. Es un modelo
**aprendido, no perfecto**: es la versión "simple" del libro (más adelante el libro
construye una más fuerte).

## Estructura del proyecto

```
ttt-app/
├── index.html              # la aplicación (tablero + lógica del juego)
├── README.md               # este archivo
└── model/
    ├── ttt_model.json      # arquitectura del modelo (topología + manifiesto de pesos)
    └── ttt_model.weights.bin  # pesos entrenados
```

## Origen del modelo

Los archivos del modelo provienen del repositorio oficial del libro:
`https://github.com/GantMan/learn-tfjs` → `chapter5/simple/simple-ttt-model`

Se clonó solo esa carpeta usando *partial clone* + *sparse-checkout*:

```bash
git clone --no-checkout --depth 1 --filter=blob:none https://github.com/GantMan/learn-tfjs.git
cd learn-tfjs
git sparse-checkout init --cone
git sparse-checkout set chapter5/simple/simple-ttt-model
git checkout
```
