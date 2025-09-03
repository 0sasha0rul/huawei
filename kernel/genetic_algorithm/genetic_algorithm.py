#!/usr/bin/env python
# coding: utf-8

# In[11]:


import networkx as nx
import matplotlib.pyplot as plt
import itertools
import random
import copy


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


G = load_graph_from_gml("simulated_annealing_layout_40.gml")
G = G.to_undirected()
draw_graph(G, "graph.svg")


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


# In[26]:


# ==== Настройки генетического алгоритма ====
POPULATION_SIZE = 155
GENERATIONS = 1300
MUTATION_RATE = 0.2
TOURNAMENT_SIZE = 7
COORDINATE_RANGE = (0, 1000)  # Окно координат (x, y)


# In[8]:


# === Генерация случайного расположения узлов ===
def random_position(G):
    return {
        node: (
            random.uniform(*COORDINATE_RANGE),
            random.uniform(*COORDINATE_RANGE)
        )
        for node in G.nodes
    }

# === Применение позиции к графу ===
def apply_position(G, pos):
    for node, (x, y) in pos.items():
        G.nodes[node]['graphics']['x'] = float(x)
        G.nodes[node]['graphics']['y'] = float(y)


# === Фитнес-функция: количество пересечений ===
def fitness(G, pos):
    return count_crossings(G, pos)

# === Турнирная селекция ===
def tournament_selection(population, fitnesses):
    selected = random.sample(list(zip(population, fitnesses)), TOURNAMENT_SIZE)
    return min(selected, key=lambda x: x[1])[0]

# === Кроссовер: комбинирование координат ===
def crossover(parent1, parent2):
    child = {}
    for node in parent1:
        if random.random() < 0.5:
            child[node] = parent1[node]
        else:
            child[node] = parent2[node]
    return child

# === Мутация координат ===
def mutate(position):
    mutated = copy.deepcopy(position)
    for node in mutated:
        if random.random() < MUTATION_RATE:
            dx = random.uniform(-50, 50)
            dy = random.uniform(-50, 50)
            x, y = mutated[node]
            mutated[node] = (
                min(max(x + dx, COORDINATE_RANGE[0]), COORDINATE_RANGE[1]),
                min(max(y + dy, COORDINATE_RANGE[0]), COORDINATE_RANGE[1])
            )
    return mutated

# === Основной цикл ГА ===
def genetic_algorithm_layout(G):
    population = [random_position(G) for _ in range(POPULATION_SIZE)]

    for generation in range(GENERATIONS):
        fitnesses = [(pos, fitness(G, pos)) for pos in population]
        fitnesses.sort(key=lambda x: x[1])
        best_fit = fitnesses[0][1]
        print(f"Поколение {generation + 1}/{GENERATIONS}: {best_fit} пересечений")

        next_generation = [fitnesses[0][0]]  # элита

        while len(next_generation) < POPULATION_SIZE:
            parent1 = tournament_selection(population, [f for _, f in fitnesses])
            parent2 = tournament_selection(population, [f for _, f in fitnesses])
            child = crossover(parent1, parent2)
            child = mutate(child)
            next_generation.append(child)

        population = next_generation

    # Вернуть лучшую позицию
    final_fitnesses = [(pos, fitness(G, pos)) for pos in population]
    best_pos = min(final_fitnesses, key=lambda x: x[1])[0]
    return best_pos

# === Сохранение графа в GML с координатами ===
def save_graph_with_positions(G, pos, filename="genetic_algorithm.gml"):
    apply_position(G, pos)
    nx.write_gml(G, filename)


# In[9]:


def fix_node_positions(G):
    for node in G.nodes:
        graphics = G.nodes[node].get('graphics', {})
        try:
            graphics['x'] = float(graphics['x'])
            graphics['y'] = float(graphics['y'])
        except (ValueError, TypeError):
            graphics['x'] = 0.0
            graphics['y'] = 0.0


# In[27]:


G = load_graph_from_gml("simulated_annealing_layout_40.gml")
G = G.to_undirected()
draw_graph(G, "graph.svg")
best_pos = genetic_algorithm_layout(G)

print("Лучшее положение (по алгоритму):", fitness(G, best_pos))
apply_position(G, best_pos)
print("После применения к графу:", fitness(G, None))

draw_graph(G, "genetic_result.svg")  # Убираем аргумент pos
save_graph_with_positions(G, best_pos, filename="genetic_algorithm.gml")


# In[38]:


G2 = load_graph_from_gml("genetic_algorithm.gml")
G2 = G2.to_undirected()
fix_node_positions(G2)

# Проверяем пересечения
print("Пересечений после загрузки и исправления:", count_crossings(G2))

# Рисуем
draw_graph(G2, "final_fixed.svg")


# In[37]:


G = nx.read_gml ('genetic_algorithm.gml', label='id')
G = G.to_undirected()
fix_node_positions(G)
node_list = list(G.nodes())
node_to_idx = {node: i for i, node in enumerate(node_list)}
edges = [(node_to_idx[u], node_to_idx[v]) for u, v in G.edges()]
crossings = count_crossings (G) 
print(f'Количество пересечений в исходном графе: {crossings}')


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




