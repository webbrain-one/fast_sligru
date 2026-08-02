

`fast_sligru` es una implementación de código abierto en CUDA que constituye la versión pública más rápida de las [Unidades Recurrentes Ligeras con Puerta Estabilizadas](https://arxiv.org/abs/2302.10144). La implementación admite fp16, fp32 y fp64. Está basada en PyTorch y es compatible con él directamente.

Evaluamos el rendimiento del SLi-GRU en LibriSpeech y redujimos el tiempo de entrenamiento para una época en una sola GPU (A100 de 80 Gb) de 7h19 a 2h33.

Para preguntas o comentarios sobre `fast_sligru`, abra un problema en GitHub o envíeme un correo electrónico a [adel.moumen@univ-avignon.fr](mailto:adel.moumen@univ-avignon.fr).

## Rendimiento en GPU
Evaluado en una sola Tesla V100s (32 Gb) (ver: benchmark/benchmark.py). Las mejoras son más pronunciadas al ejecutar con secuencias más largas. Cada SLi-GRU está compuesto por 4 capas de 512 unidades. El tamaño de la entrada es 1024. El tamaño del lote es 16.

**Paso directo:**
| *Batch*=16                 | SLi-GRU rápido (CUDA+PyTorch) | SLi-GRU lento (PyTorch) |
|-----------------------------------|-------|---------|
| *L*=100                           | 0.05 s| 0.11 s   |
| *L*=500                           | 0.25 s| 0.55 s   |
| *L*=1000                          | 0.50 s| 1.11 s   |
| *L*=2000                          | 1.02 s| 2.26 s   |
| *L*=3000                          | 1.55 s| 3.39 s   |


**Paso inverso:**
| *Batch*=16                 | SLi-GRU rápido (CUDA+PyTorch) | SLi-GRU lento (PyTorch) |
|-----------------------------------|-------|---------|
| *L*=100                           | 0.15 s| 0.25 s   |
| *L*=500                           | 0.63 s| 1.29 s   |
| *L*=1000                          | 1.27 s| 3.68 s   |
| *L*=2000                          | 2.65 s| 11.87 s   |
| *L*=3000                          | 3.84 s| 24.39 s   |

## Cómo usarlo con SpeechBrain
Solo tiene que cambiar el nombre de la clase de RNN en su archivo yaml.
Consulte ASR seq2seq LibriSpeech: [SpeechBrain](
  https://github.com/speechbrain/speechbrain/blob/develop/recipes/LibriSpeech/ASR/seq2seq/hparams/train_BPE_1000.yaml#L89
)
```yaml
# in your yaml file
rnn_class: !name:fast_sligru.fast_ligru.LiGRU
# or if you want to use the SLi-GRU
rnn_class: !name:fast_sligru.fast_sligru.SLiGRU
```

## Cómo usarlo con PyTorch
```python
import torch
from fast_sligru import fast_sligru

batch, time, feats = 10, 10, 10
hidden_size, num_layer, dropout = 512, 4, 0.1

device = "cuda" # it works with CPU too

inp_tensor = torch.randn((batch, time, feats), requires_grad=False).to(device)
net = fast_sligru.SLiGRU( 
    input_shape=inp_tensor.shape,
    hidden_size=hidden_size,
    num_layers=num_layer,
    dropout=dropout,
).to(device)

# forward
out_tensor, _ = net(inp_tensor)

# backward
out_tensor.sum().backward()
```

### Cómo instalarlo
Para compilar el paquete:
```bash
git clone https://github.com/Adel-Moumen/fast_sligru.git
cd fast_sligru/
pip install -r requirements.txt
pip install -e .
```

## Cómo citar este trabajo
Para citar este trabajo, utilice la siguiente entrada en BibTeX:
```
@INPROCEEDINGS{10095763,
  author={Moumen, Adel and Parcollet, Titouan},
  booktitle={ICASSP 2023 - 2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)}, 
  title={Stabilising and Accelerating Light Gated Recurrent Units for Automatic Speech Recognition}, 
  year={2023},
  volume={},
  number={},
  pages={1-5},
  doi={10.1109/ICASSP49357.2023.10095763}
}
```

## Licencia
[Apache 2.0](LICENSE)
