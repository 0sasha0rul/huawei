#!/usr/bin/env python
# coding: utf-8

# In[1]:


import random
import copy
import matplotlib.pyplot as plt
import networkx as nx


# In[2]:


def load_graph_from_gml(gml_file_path: str) -> nx.DiGraph:
    """
    Загружает граф из GML-файла и возвращает его как объект networkx.DiGraph.
    """
    G = nx.read_gml(gml_file_path, label='id')
    return G


# In[3]:


def draw_graph(G: nx.DiGraph, output_svg_path: str):
    """
    Отрисовывает граф G и сохраняет изображение в SVG.
    Использует координаты узлов из блока graphics.
    """
    # Получаем позиции из graphics (x, y)
    pos = {}
    for node_id, data in G.nodes(data=True):
        graphics = data.get("graphics", {})
        x = graphics.get("x", 0)
        y = graphics.get("y", 0)
        pos[node_id] = (x, -y)  # Инвертируем Y для корректной ориентации

    # Настройка отрисовки
    plt.figure(figsize=(8, 8))
    ax = plt.gca()
    ax.set_aspect('equal')

    nx.draw_networkx_nodes(G, pos, node_color='white', edgecolors='black', node_size=400)
    nx.draw_networkx_labels(G, pos)
    nx.draw_networkx_edges(G, pos, edge_color='black', arrows=True, arrowsize=20)

    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_svg_path, format='svg')
    plt.close()


# In[4]:


G = load_graph_from_gml("graph_IndivMinCrossings.gml")
G = G.to_undirected()
draw_graph(G, "graph_2.svg")


# In[5]:


def count_crossings(G, pos=None):
    """Точный подсчёт пересечений рёбер с учётом:
    - Исключения пересечений в общих вершинах
    - Корректной обработки параллельных отрезков
    - Защиты от ошибок округления"""
    
    def ccw(A, B, C):
        """Проверка ориентации трёх точек"""
        return (B[0]-A[0])*(C[1]-A[1]) - (B[1]-A[1])*(C[0]-A[0])

    def segments_intersect(A, B, C, D):
        """Проверяет пересечение отрезков AB и CD"""
        # Проверка общих вершин
        if {A, B} & {C, D}:
            return False
        
        # Быстрая проверка ограничивающими прямоугольниками
        if max(A[0], B[0]) < min(C[0], D[0]):
            return False
        if min(A[0], B[0]) > max(C[0], D[0]):
            return False
        if max(A[1], B[1]) < min(C[1], D[1]):
            return False
        if min(A[1], B[1]) > max(C[1], D[1]):
            return False
        
        # Основная проверка пересечения
        o1 = ccw(A, B, C)
        o2 = ccw(A, B, D)
        o3 = ccw(C, D, A)
        o4 = ccw(C, D, B)
        
        # Общий случай пересечения
        if (o1 * o2 < 0) and (o3 * o4 < 0):
            return True
        
        # Коллинеарные случаи
        eps = 1e-9
        if abs(o1) < eps and on_segment(A, C, B):
            return True
        if abs(o2) < eps and on_segment(A, D, B):
            return True
        if abs(o3) < eps and on_segment(C, A, D):
            return True
        if abs(o4) < eps and on_segment(C, B, D):
            return True
        
        return False

    def on_segment(A, P, B):
        """Проверяет, лежит ли точка P на отрезке AB"""
        return (min(A[0], B[0]) - 1e-9 <= P[0] <= max(A[0], B[0]) + 1e-9 and 
                min(A[1], B[1]) - 1e-9 <= P[1] <= max(A[1], B[1]) + 1e-9)

    # Основная логика функции
    crossings = 0
    edges = list(G.edges())
    
    # Получение позиций
    pos_dict = {}
    if pos is not None:
        # Обработка разных форматов pos
        if isinstance(pos, dict):
            pos_dict = pos
        else:
            pos_dict = {node: (float(pos[i][0]), float(pos[i][1])) 
                       for i, node in enumerate(G.nodes())}
    else:
        pos_dict = {node: (G.nodes[node].get('graphics', {}).get('x', 0.0), 
                          G.nodes[node].get('graphics', {}).get('y', 0.0)) 
                   for node in G.nodes()}
    
    # Проверка всех уникальных пар рёбер
    for i in range(len(edges)):
        (u1, v1) = edges[i]
        A = pos_dict[u1]
        B = pos_dict[v1]
        
        for j in range(i+1, len(edges)):
            (u2, v2) = edges[j]
            C = pos_dict[u2]
            D = pos_dict[v2]
            
            # Проверка на смежные рёбра
            if len({u1, v1, u2, v2}) < 4:
                continue
                
            if segments_intersect(A, B, C, D):
                crossings += 1
                
    return crossings


# In[6]:


print(f"Число пересечений рёбер: {count_crossings(G)}")


# In[7]:


ANT_COUNT = 50           # Количество кандидатов (муравьев) за итерацию
EVAPORATION_RATE = 0.2   # Коэффициент снижения дисперсии (испарения феромонов)
ITERATIONS = 1000   


# In[8]:


def apply_position(G, pos):
    """
    Применяет координаты из pos к графу G (в блок graphics)
    """
    for node, (x, y) in pos.items():
        G.nodes[node]['graphics'] = {'x': float(x), 'y': float(y)}

def save_graph_with_positions(G, pos, filename="ant_colony_algorithm.gml"):
    apply_position(G, pos)
    nx.write_gml(G, filename)

def ant_colony_layout(G):
    # Инициализируем феромоны: базовые координаты для каждого узла
    pheromones = {node: (random.uniform(0, 1000), random.uniform(0, 1000)) for node in G.nodes()}
    variance = 200.0  # Начальная дисперсия (разброс)
    best_pos = None
    best_fitness = float('inf')
    
    for iteration in range(ITERATIONS):
        candidates = []
        # Генерируем кандидатов-раскладки (муравьев)
        for ant in range(ANT_COUNT):
            candidate = {}
            for node in G.nodes():
                base = pheromones[node]
                candidate[node] = (
                    random.gauss(base[0], variance),
                    random.gauss(base[1], variance)
                )
            candidates.append(candidate)
        
        # Оценка кандидатов: вычисляем число пересечений для каждого кандидата
        for candidate in candidates:
            fit = count_crossings(G, candidate)
            if fit < best_fitness:
                best_fitness = fit
                best_pos = candidate
        
        # Обновляем феромоны: смещаем базовые координаты в сторону лучшего кандидата
        for node in G.nodes():
            pheromones[node] = (
                (pheromones[node][0] + best_pos[node][0]) / 2,
                (pheromones[node][1] + best_pos[node][1]) / 2
            )
        # Испарение феромонов: уменьшаем разброс
        variance *= (1 - EVAPORATION_RATE)
        
        print(f"Итерация {iteration+1}/{ITERATIONS}: {best_fitness} пересечений")
    
    return best_pos


# In[9]:


# Основной цикл
G = load_graph_from_gml("graph_IndivMinCrossings.gml")
G = G.to_undirected()
print(G)
# Применяем муравьиный алгоритм для укладки
best_pos = ant_colony_layout(G)

# Сохраняем результат
save_graph_with_positions(G, best_pos, filename="ant_colony_algorithm.gml")
draw_graph(G, "ant_colony_result.svg")

print("Лучшее положение (по алгоритму Муравьиных):", count_crossings(G, best_pos))


# In[ ]:




