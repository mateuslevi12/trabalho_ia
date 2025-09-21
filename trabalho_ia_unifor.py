#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trabalho Computacional de IA - Solução Completa
Regressão e Classificação com Medição de Tempo
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import time
from functools import wraps

# ============================================================================
# DECORADOR PARA MEDIR TEMPO DE EXECUÇÃO
# ============================================================================

def medir_tempo(func):
    """Decorador para medir o tempo de execução de funções"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        inicio = time.time()
        resultado = func(*args, **kwargs)
        fim = time.time()
        tempo_execucao = fim - inicio
        print(f"⏱️  {func.__name__}: {tempo_execucao:.4f} segundos")
        return resultado
    return wrapper

# ============================================================================
# PARTE 1: REGRESSÃO
# ============================================================================

print("="*80)
print("🚀 INICIANDO TRABALHO DE IA - REGRESSÃO E CLASSIFICAÇÃO")
print("="*80)

# --- Funções Auxiliares para Regressão ---

@medir_tempo
def load_regression_data(filepath):
    """Carrega os dados do arquivo aerogerador.dat"""
    print(f"📂 Carregando dados de regressão: {filepath}")
    if not os.path.exists(filepath):
        print(f"❌ ERRO: Arquivo não encontrado em {filepath}")
        return None, None
    data = np.loadtxt(filepath)
    print(f"✅ Dados carregados: {data.shape[0]} amostras")
    return data[:, 0], data[:, 1]

@medir_tempo
def prepare_regression_data(X_raw, y_raw):
    """Prepara os dados adicionando o termo de intercepto em X."""
    X = np.c_[np.ones(X_raw.shape[0]), X_raw]
    y = y_raw.reshape(-1, 1)
    print(f"✅ Dados preparados: X{X.shape}, y{y.shape}")
    return X, y

@medir_tempo
def split_data(X, y, test_size=0.2, seed=None):
    """Divide os dados em conjuntos de treino e teste."""
    indices = np.arange(X.shape[0])
    if seed is not None:
        np.random.seed(seed)
    np.random.shuffle(indices)
    
    split_point = int((1 - test_size) * X.shape[0])
    train_indices, test_indices = indices[:split_point], indices[split_point:]
    
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    
    return X_train, X_test, y_train, y_test

def calculate_rss(y_true, y_pred):
    """Calcula a Soma dos Resíduos Quadráticos (RSS)."""
    return np.sum((y_true - y_pred) ** 2)

@medir_tempo
def create_regression_plot(X_raw, y_raw):
    """Cria o gráfico de espalhamento para regressão"""
    plt.figure(figsize=(10, 6))
    plt.scatter(X_raw, y_raw, alpha=0.6, edgecolors='w')
    plt.title('Gráfico de Espalhamento: Velocidade do Vento vs. Potência Gerada')
    plt.xlabel('Velocidade do Vento (m/s)')
    plt.ylabel('Potência Gerada (kW)')
    plt.grid(True)
    plt.savefig("scatterplot_regressao.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("📊 Gráfico de regressão salvo como scatterplot_regressao.png")

# --- Modelos de Regressão ---

class MeanModel:
    """Modelo que prediz a média dos valores de treinamento."""
    def __init__(self):
        self.mean = 0

    @medir_tempo
    def fit(self, X_train, y_train):
        """Calcula a média da variável dependente."""
        self.mean = np.mean(y_train)

    def predict(self, X_test):
        """Retorna um vetor de predições com o valor da média."""
        return np.full((X_test.shape[0], 1), self.mean)

class OLS:
    """Modelo de Mínimos Quadrados Ordinários (MQO)."""
    def __init__(self):
        self.beta = None

    @medir_tempo
    def fit(self, X_train, y_train):
        """Estima os parâmetros beta usando a equação normal."""
        try:
            self.beta = np.linalg.inv(X_train.T @ X_train) @ X_train.T @ y_train
        except np.linalg.LinAlgError:
            self.beta = np.linalg.pinv(X_train.T @ X_train) @ X_train.T @ y_train

    def predict(self, X_test):
        """Realiza predições usando os parâmetros beta estimados."""
        return X_test @ self.beta

class Ridge(OLS):
    """Modelo de Regressão Ridge (MQO com regularização Tikhonov)."""
    def __init__(self, lambda_val=0.25):
        super().__init__()
        self.lambda_val = lambda_val

    @medir_tempo
    def fit(self, X_train, y_train):
        """Estima os parâmetros beta com regularização L2."""
        identity_matrix = np.identity(X_train.shape[1])
        identity_matrix[0, 0] = 0  # Não regulariza o intercepto
        try:
            self.beta = np.linalg.inv(X_train.T @ X_train + self.lambda_val * identity_matrix) @ X_train.T @ y_train
        except np.linalg.LinAlgError:
            self.beta = np.linalg.pinv(X_train.T @ X_train + self.lambda_val * identity_matrix) @ X_train.T @ y_train

@medir_tempo
def run_regression_simulation():
    """Executa a simulação de Monte Carlo para regressão"""
    print("\n🔄 INICIANDO SIMULAÇÃO DE REGRESSÃO")
    
    # 1. Carregar e visualizar os dados
    X_raw, y_raw = load_regression_data('aerogerador.dat')
    if X_raw is None:
        return
    
    create_regression_plot(X_raw, y_raw)
    
    # 2. Preparar os dados
    X, y = prepare_regression_data(X_raw, y_raw)

    # 3. Definir modelos (usando 'lambda' em vez de λ para evitar problemas de encoding)
    lambdas = [0.25, 0.5, 0.75, 1.0]
    models = {
        "Media": MeanModel(),
        "MQO Tradicional": OLS(),
    }
    for l in lambdas:
        models[f"MQO Regularizado (lambda={l})"] = Ridge(lambda_val=l)

    num_rounds = 500
    results = {name: [] for name in models.keys()}

    print(f"🎯 Executando {num_rounds} rodadas de Monte Carlo...")
    
    # 4. Simulação de Monte Carlo
    inicio_simulacao = time.time()
    for i in range(num_rounds):
        if (i + 1) % 100 == 0:
            print(f"   Rodada {i+1}/{num_rounds}...")
        
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, seed=i)
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            rss = calculate_rss(y_test, y_pred)
            results[name].append(rss)
    
    fim_simulacao = time.time()
    print(f"⏱️  Simulação completa: {fim_simulacao - inicio_simulacao:.2f} segundos")

    # 5. Calcular e salvar estatísticas
    print("\n📊 RESULTADOS DA REGRESSÃO:")
    print("-" * 60)
    with open("resultados_regressao.txt", "w", encoding='utf-8') as f:
        f.write("Resultados da Simulação de Monte Carlo (RSS)\n")
        f.write("--------------------------------------------------\n")
        for name, rss_values in results.items():
            stats = {
                "Media": np.mean(rss_values),
                "Desvio-Padrao": np.std(rss_values),
                "Maior Valor": np.max(rss_values),
                "Menor Valor": np.min(rss_values)
            }
            print(f"🔹 {name}:")
            f.write(f"Modelo: {name}\n")
            for stat, value in stats.items():
                print(f"   {stat}: {value:.4f}")
                f.write(f"  {stat}: {value:.4f}\n")
            f.write("\n")
            print()
    
    print("💾 Resultados salvos em resultados_regressao.txt")

# ============================================================================
# PARTE 2: CLASSIFICAÇÃO
# ============================================================================

# --- Funções Auxiliares para Classificação ---

@medir_tempo
def load_classification_data(filepath):
    """Carrega os dados do arquivo EMGsDataset.csv"""
    print(f"📂 Carregando dados de classificação: {filepath}")
    if not os.path.exists(filepath):
        print(f"❌ ERRO: Arquivo não encontrado em {filepath}")
        return None, None
    data = np.genfromtxt(filepath, delimiter=",")
    X = data[:2, :].T
    y = data[2, :].astype(int)
    print(f"✅ Dados carregados: {X.shape[0]} amostras, {len(np.unique(y))} classes")
    return X, y

def to_one_hot(y, num_classes):
    """Converte um vetor de rótulos para o formato one-hot encoding."""
    return np.eye(num_classes)[y - 1]

def calculate_accuracy(y_true, y_pred):
    """Calcula a acurácia."""
    return np.mean(y_true == y_pred)

@medir_tempo
def create_classification_plot(X, y):
    """Cria o gráfico de espalhamento para classificação"""
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap="viridis", alpha=0.5, s=5)
    plt.title("Gráfico de Espalhamento: Sinais EMG por Expressão Facial")
    plt.xlabel("Sensor 1 (Corrugador do Supercílio)")
    plt.ylabel("Sensor 2 (Zigomático Maior)")
    plt.legend(handles=scatter.legend_elements()[0], 
              labels=["Neutro", "Sorriso", "Sobrancelhas", "Surpreso", "Rabugento"])
    plt.grid(True)
    plt.savefig("scatterplot_classificacao.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("📊 Gráfico de classificação salvo como scatterplot_classificacao.png")

# --- Modelos de Classificação ---

class OLSClassifier:
    """Classificador usando Mínimos Quadrados Ordinários."""
    def __init__(self):
        self.beta = None

    @medir_tempo
    def fit(self, X_train, y_train_one_hot):
        X_b = np.c_[np.ones(X_train.shape[0]), X_train]
        self.beta = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y_train_one_hot

    def predict(self, X_test):
        X_b = np.c_[np.ones(X_test.shape[0]), X_test]
        scores = X_b @ self.beta
        return np.argmax(scores, axis=1) + 1

class GaussianClassifier:
    """Classificador Gaussiano Geral."""
    def __init__(self, shared_cov=False, aggregated_cov=False, naive=False, friedman_lambda=None):
        self.priors, self.means, self.covs, self.classes = [None] * 4
        self.shared_cov = shared_cov
        self.aggregated_cov = aggregated_cov
        self.naive = naive
        self.friedman_lambda = friedman_lambda

    @medir_tempo
    def fit(self, X_train, y_train):
        self.classes = np.unique(y_train)
        n_samples, n_features = X_train.shape
        
        self.priors = {c: np.mean(y_train == c) for c in self.classes}
        self.means = {c: np.mean(X_train[y_train == c], axis=0) for c in self.classes}
        
        if self.shared_cov:
            shared_covariance = np.zeros((n_features, n_features))
            for c in self.classes:
                class_samples = X_train[y_train == c]
                shared_covariance += (len(class_samples) - 1) * np.cov(class_samples, rowvar=False)
            self.covs = shared_covariance / (n_samples - len(self.classes))
        elif self.aggregated_cov:
            self.covs = np.cov(X_train, rowvar=False)
        else:
            self.covs = {c: np.cov(X_train[y_train == c], rowvar=False) for c in self.classes}
            if self.naive:
                for c in self.classes:
                    self.covs[c] = np.diag(np.diag(self.covs[c]))
            if self.friedman_lambda is not None:
                agg_cov = np.cov(X_train, rowvar=False)
                for c in self.classes:
                    self.covs[c] = (1 - self.friedman_lambda) * self.covs[c] + self.friedman_lambda * agg_cov

    def _vectorized_pdf(self, X, mean, cov):
        n_features = X.shape[1]
        cov_reg = cov + np.eye(n_features) * 1e-6
        try:
            inv_cov = np.linalg.inv(cov_reg)
            det_cov = np.linalg.det(cov_reg)
        except np.linalg.LinAlgError:
            return np.zeros(X.shape[0])
        if det_cov <= 0:
            return np.zeros(X.shape[0])
        
        norm_const = 1.0 / (np.power(2 * np.pi, n_features / 2) * np.sqrt(det_cov))
        diff = X - mean
        exponent = -0.5 * np.sum(diff @ inv_cov * diff, axis=1)
        return norm_const * np.exp(exponent)

    def predict(self, X_test):
        posteriors = np.zeros((X_test.shape[0], len(self.classes)))
        for i, c in enumerate(self.classes):
            prior = self.priors[c]
            mean = self.means[c]
            cov = self.covs if (self.shared_cov or self.aggregated_cov) else self.covs[c]
            likelihood = self._vectorized_pdf(X_test, mean, cov)
            posteriors[:, i] = prior * likelihood
        return self.classes[np.argmax(posteriors, axis=1)]

@medir_tempo
def run_classification_simulation():
    """Executa a simulação de Monte Carlo para classificação"""
    print("\n🔄 INICIANDO SIMULAÇÃO DE CLASSIFICAÇÃO")
    
    # 1. Carregar e visualizar os dados
    X, y = load_classification_data("EMGsDataset.csv")
    if X is None:
        return

    create_classification_plot(X, y)

    # 2. Definir modelos (usando 'lambda' em vez de λ)
    lambdas = [0.25, 0.5, 0.75]
    models = {
        "MQO Tradicional": OLSClassifier(),
        "Gaussiano Tradicional": GaussianClassifier(),
        "Gaussiano (Cov. Iguais)": GaussianClassifier(shared_cov=True),
        "Gaussiano (Cov. Agregada)": GaussianClassifier(aggregated_cov=True),
        "Naive Bayes": GaussianClassifier(naive=True),
    }
    for l in lambdas:
        models[f"Gaussiano Regularizado (lambda={l})"] = GaussianClassifier(friedman_lambda=l)

    num_rounds = 500
    num_classes = len(np.unique(y))
    results = {name: [] for name in models.keys()}

    print(f"🎯 Executando {num_rounds} rodadas de Monte Carlo...")
    
    # 3. Simulação de Monte Carlo
    inicio_simulacao = time.time()
    for i in range(num_rounds):
        if (i + 1) % 100 == 0:
            print(f"   Rodada {i+1}/{num_rounds}...")
        
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, seed=i)
        y_train_one_hot = to_one_hot(y_train, num_classes)

        for name, model in models.items():
            if isinstance(model, OLSClassifier):
                model.fit(X_train, y_train_one_hot)
            else:
                model.fit(X_train, y_train)
            
            y_pred = model.predict(X_test)
            acc = calculate_accuracy(y_test, y_pred)
            results[name].append(acc)
    
    fim_simulacao = time.time()
    print(f"⏱️  Simulação completa: {fim_simulacao - inicio_simulacao:.2f} segundos")

    # 4. Calcular e salvar estatísticas
    print("\n📊 RESULTADOS DA CLASSIFICAÇÃO:")
    print("-" * 60)
    with open("resultados_classificacao.txt", "w", encoding='utf-8') as f:
        f.write("Resultados da Simulação de Monte Carlo (Acurácia)\n")
        f.write("--------------------------------------------------\n")
        for name, acc_values in results.items():
            stats = {
                "Media": np.mean(acc_values),
                "Desvio-Padrao": np.std(acc_values),
                "Maior Valor": np.max(acc_values),
                "Menor Valor": np.min(acc_values)
            }
            print(f"🔹 {name}:")
            f.write(f"Modelo: {name}\n")
            for stat, value in stats.items():
                print(f"   {stat}: {value:.4f}")
                f.write(f"  {stat}: {value:.4f}\n")
            f.write("\n")
            print()
    
    print("💾 Resultados salvos em resultados_classificacao.txt")

# ============================================================================
# EXECUÇÃO PRINCIPAL
# ============================================================================

@medir_tempo
def main():
    """Função principal que executa todo o trabalho"""
    print("🚀 Iniciando execução completa do trabalho...")
    
    # Executar regressão
    run_regression_simulation()
    
    print("\n" + "="*80)
    
    # Executar classificação
    run_classification_simulation()
    
    print("\n" + "="*80)
    print("✅ TRABALHO CONCLUÍDO COM SUCESSO!")
    print("📁 Arquivos gerados:")
    print("   - scatterplot_regressao.png")
    print("   - scatterplot_classificacao.png") 
    print("   - resultados_regressao.txt")
    print("   - resultados_classificacao.txt")
    print("="*80)

if __name__ == "__main__":
    inicio_total = time.time()
    main()
    fim_total = time.time()
    print(f"\n⏱️  TEMPO TOTAL DE EXECUÇÃO: {fim_total - inicio_total:.2f} segundos")
