"""Jarvis en PyTorch: EXACTAMENTE la misma red que gpt.py de Mileen.

Mismas piezas y en el mismo orden:
  posición aprendida + tokens -> bloques (LayerNorm -> atención -> atajo,
  LayerNorm -> MLP con GELU -> atajo) -> LayerNorm -> cabeza.
Por eso un cerebro de Mileen (.npz) se carga aquí y sigue aprendiendo desde
donde iba, y lo que aprende aquí se vuelve a guardar en .npz para que la
página y los demás scripts de Mileen lo sigan usando.

Lo que gana con PyTorch: atención rápida (FlashAttention), bf16 en la GPU,
AdamW "fused" y torch.compile.
"""
import json
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Bloque(nn.Module):
    def __init__(self, d, cabezas):
        super().__init__()
        self.h = cabezas
        self.n1 = nn.LayerNorm(d, eps=1e-5)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.salida = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d, eps=1e-5)
        self.mlp1 = nn.Linear(d, 4 * d)
        self.mlp2 = nn.Linear(4 * d, d)

    def forward(self, x):
        b, t, d = x.shape
        z = self.n1(x)

        def cabezas(y):
            return y.view(b, t, self.h, d // self.h).transpose(1, 2)

        q, k, v = cabezas(self.q(z)), cabezas(self.k(z)), cabezas(self.v(z))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.salida(a.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp2(F.gelu(self.mlp1(self.n2(x)), approximate="tanh"))


class JarvisGPT(nn.Module):
    def __init__(self, vocabulario, contexto=128, d=256, capas=4, cabezas=4,
                 semilla=0):
        super().__init__()
        self.config = dict(vocabulario=vocabulario, contexto=contexto, d=d,
                           capas=capas, cabezas=cabezas, semilla=semilla)
        self.tokens = nn.Embedding(vocabulario, d)
        self.posiciones = nn.Embedding(contexto, d)
        self.bloques = nn.ModuleList(Bloque(d, cabezas) for _ in range(capas))
        self.norma = nn.LayerNorm(d, eps=1e-5)
        self.cabeza = nn.Linear(d, vocabulario)

    def forward(self, ids, objetivos=None, pesos=None):
        t = ids.shape[1]
        x = self.tokens(ids) + self.posiciones(torch.arange(t, device=ids.device))
        for bloque in self.bloques:
            x = bloque(x)
        calif = self.cabeza(self.norma(x))
        if objetivos is None:
            return calif
        perdida = F.cross_entropy(calif.float().reshape(-1, calif.shape[-1]),
                                  objetivos.reshape(-1), reduction="none")
        if pesos is None:
            return calif, perdida.mean()
        pesos = pesos.reshape(-1).float()
        return calif, (perdida * pesos).sum() / pesos.sum().clamp(min=1.0)

    # ------------------------------------------------ orden de Mileen
    def parametros_mileen(self):
        """Lista de (tensor, ¿se transpone?) en el MISMO orden que
        GPT.parametros() de Mileen. Mileen guarda los pesos de Lineal como
        entrada × salida; PyTorch como salida × entrada."""
        p = [(self.tokens.weight, False), (self.posiciones.weight, False)]
        for b in self.bloques:
            p += [(b.n1.weight, False), (b.n1.bias, False),
                  (b.n2.weight, False), (b.n2.bias, False)]
            for lin in (b.q, b.k, b.v, b.salida, b.mlp1, b.mlp2):
                p += [(lin.weight, True), (lin.bias, False)]
        p += [(self.norma.weight, False), (self.norma.bias, False),
              (self.cabeza.weight, True), (self.cabeza.bias, False)]
        return p

    @classmethod
    def desde_npz(cls, ruta):
        datos = np.load(ruta)
        modelo = cls(**json.loads(str(datos["config"])))
        with torch.no_grad():
            for i, (p, trans) in enumerate(modelo.parametros_mileen()):
                a = torch.from_numpy(np.asarray(datos[f"p{i}"], dtype=np.float32))
                p.copy_(a.T if trans else a)
        return modelo

    @staticmethod
    def pasos_en_npz(ruta):
        """Paso guardado dentro del .npz (None si es de antes o de Mileen)."""
        datos = np.load(ruta)
        return int(datos["pasos"]) if "pasos" in datos else None

    def guardar_npz(self, ruta, pasos=None):
        """Guarda en el formato de Mileen (gpt.py lo carga igual que siempre)."""
        arrays = {}
        if pasos is not None:
            arrays["pasos"] = np.array(pasos, dtype=np.int64)
        for i, (p, trans) in enumerate(self.parametros_mileen()):
            a = p.detach().float().cpu()
            arrays[f"p{i}"] = (a.T if trans else a).contiguous().numpy()
        np.savez(ruta, config=json.dumps(self.config), **arrays)

    # ------------------------------------------------ escribir
    @torch.no_grad()
    def generar(self, inicio, cuantos=40, temperatura=0.8, top_k=40,
                semilla=None, parar_en=None):
        dispositivo = self.cabeza.weight.device
        gen = torch.Generator(device="cpu")
        if semilla is not None:
            gen.manual_seed(int(semilla))
        tokens = list(inicio)
        contexto = self.config["contexto"]
        for _ in range(cuantos):
            ventana = torch.tensor([tokens[-contexto:]], device=dispositivo)
            calif = self(ventana)[0, -1].float().cpu() / temperatura
            if top_k:
                corte = torch.topk(calif, min(top_k, calif.numel())).values[-1]
                calif[calif < corte] = -math.inf
            p = torch.softmax(calif, dim=-1)
            siguiente = int(torch.multinomial(p, 1, generator=gen))
            tokens.append(siguiente)
            if parar_en is not None and siguiente in parar_en:
                break
        return tokens
