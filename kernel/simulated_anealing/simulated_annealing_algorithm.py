#!/usr/bin/env python
# coding: utf-8

# In[22]:


import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
import random
import copy
import math
import torch


# In[31]:


def load_graph_from_gml(gml_file_path: str) -> nx.DiGraph:
    """
    Загружает граф из GML-файла и возвращает его как объект networkx.DiGraph.
    """
    G = nx.read_gml(gml_file_path, label='id')
    return G


# In[30]:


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


# In[32]:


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


# In[33]:


# === Генерация случайной позиции ===
def random_position(G):
    return {
        node: (
            random.uniform(0, 1000),
            random.uniform(0, 1000)
        )
        for node in G.nodes
    }

# === Применение позиции к графу ===
def apply_position(G, pos):
    for node, (x, y) in pos.items():
        G.nodes[node]['graphics']['x'] = float(x)
        G.nodes[node]['graphics']['y'] = float(y)

# === Алгоритм имитации отжига ===
def simulated_annealing_layout(G):
    current_pos = random_position(G)
    current_fitness = count_crossings(G, current_pos)
    best_pos = current_pos
    best_fitness = current_fitness

    temperature = INITIAL_TEMPERATURE

    while temperature > FINAL_TEMPERATURE:
        for _ in range(ITERATIONS_PER_TEMP):
            # Генерируем новое решение (случайное изменение позиции)
            new_pos = mutate(current_pos)
            new_fitness = count_crossings(G, new_pos)

            # Если новое решение лучше, принимаем его
            if new_fitness < current_fitness:
                current_pos = new_pos
                current_fitness = new_fitness

                # Обновляем лучшее решение
                if new_fitness < best_fitness:
                    best_pos = new_pos
                    best_fitness = new_fitness
            else:
                # Если новое решение хуже, принимаем его с вероятностью exp(-delta/T)
                delta = new_fitness - current_fitness
                acceptance_prob = math.exp(-delta / temperature)
                if random.random() < acceptance_prob:
                    current_pos = new_pos
                    current_fitness = new_fitness

        # Охлаждаем температуру
        temperature *= COOLING_RATE
        print(f"Температура: {temperature:.2f}, Пересечений: {best_fitness}")

    return best_pos

# === Мутация: случайные изменения положения узлов ===
def mutate(position):
    mutated = copy.deepcopy(position)
    for node in mutated:
        dx = random.uniform(-50, 50)
        dy = random.uniform(-50, 50)
        x, y = mutated[node]
        mutated[node] = (
            min(max(x + dx, 0), 1000),  # Ограничение координат в пределах (0, 1000)
            min(max(y + dy, 0), 1000)
        )
    return mutated

# === Сохранение графа в GML с координатами ===
def save_graph_with_positions(G, pos, filename="simulated_annealing_layout.gml"):
    apply_position(G, pos)
    nx.write_gml(G, filename)


# In[ ]:


''' параментры для 44 пересечний
INITIAL_TEMPERATURE = 1000.0  # Начальная температура
FINAL_TEMPERATURE = 1.0       # Конечная температура
COOLING_RATE = 0.995          # Скорость охлаждения
ITERATIONS_PER_TEMP = 100 ''' 

'''параментры для 43 пересечний
INITIAL_TEMPERATURE = 1000.0  # Начальная температура
FINAL_TEMPERATURE = 1.0       # Конечная температура
COOLING_RATE = 0.995          # Скорость охлаждения
ITERATIONS_PER_TEMP = 200 '''

'''параментры для 42 пересечний
INITIAL_TEMPERATURE = 1500.0  # Начальная температура
FINAL_TEMPERATURE = 1.0       # Конечная температура
COOLING_RATE = 0.998          # Скорость охлаждения
ITERATIONS_PER_TEMP = 200 '''
'''параметры для 40 пересечений, запускала на simulated_annealing_layout_44.gml
INITIAL_TEMPERATURE = 1500.0  # Начальная температура
FINAL_TEMPERATURE = 1.0       # Конечная температура
COOLING_RATE = 0.997          # Скорость охлаждения
ITERATIONS_PER_TEMP = 300 '''
'''параментры для 40_2 запускала на simulated_annealing_layout_42.gml
INITIAL_TEMPERATURE = 1000.0  # Начальная температура
FINAL_TEMPERATURE = 1.0       # Конечная температура
COOLING_RATE = 0.997          # Скорость охлаждения
ITERATIONS_PER_TEMP = 200 '''
'''параметры для 38 запускала н а simulated_annealing_layout_40_2.gml
INITIAL_TEMPERATURE = 1000.0  # Начальная температура
FINAL_TEMPERATURE = 1.0       # Конечная температура
COOLING_RATE = 0.997          # Скорость охлаждения
ITERATIONS_PER_TEMP = 300 '''
''' параметры для 39, запускала на simulated_annealing_layout_38.gml
INITIAL_TEMPERATURE = 700.0  # Начальная температура
FINAL_TEMPERATURE = 1.0       # Конечная температура
COOLING_RATE = 0.997          # Скорость охлаждения
ITERATIONS_PER_TEMP = 300 '''
'''ПАРАметры для 36, запускаала на simulated_annealing_layout_38.gml
INITIAL_TEMPERATURE = 1200.0  # Начальная температура
FINAL_TEMPERATURE = 1.0       # Конечная температура
COOLING_RATE = 0.998          # Скорость охлаждения
ITERATIONS_PER_TEMP = 300 '''


# In[53]:


INITIAL_TEMPERATURE = 1000.0  # Начальная температура
FINAL_TEMPERATURE = 1.0       # Конечная температура
COOLING_RATE = 0.996          # Скорость охлаждения
ITERATIONS_PER_TEMP = 200 


# In[54]:


# Основной цикл программы
G = load_graph_from_gml("simulated_annealing_layout_36.gml")
G = G.to_undirected()

draw_graph(G, "graph.svg")
best_pos = simulated_annealing_layout(G)

print("Лучшее положение (по алгоритму имитации отжига):", count_crossings(G, best_pos))
apply_position(G, best_pos)
print("После применения к графу:", count_crossings(G, None))

draw_graph(G, "simulated_annealing_result.svg")  # Убираем аргумент pos
save_graph_with_positions(G, best_pos, filename="simulated_annealing_layout.gml")


# In[9]:


G = load_graph_from_gml("simulated_annealing_layout.gml")
G = G.to_undirected()


# In[10]:


print(f"Число пересечений рёбер: {count_crossings(G)}")


# In[11]:


def count_crossings(G, pos=None):
    crossings = 0
    edges = list(G.edges())
    n = len(edges)

    if pos is not None:
    # Преобразуем позиции в словарь
        pos_dict = {node: (pos[i][0].item(), pos[i][1].item()) for i, node in enumerate(G.nodes ())}
    else:
        pos_dict = {node: (G.nodes[node][ 'graphics']['x'], G. nodes [node][ 'graphics']['y']) for node in G.nodes ()}
    # Проверяем каждую пару рёбер
    
    for i in range(n):
        for j in range(i + 1, n):
            u1, v1 = edges[i]
            u2, v2 = edges [j]
            # Координаты точек
            A = pos_dict[u1]
            B = pos_dict[v1]
            C = pos_dict[u2]
            D = pos_dict[v2]
            # Векторы направлений
            dir1 = (B[0] - A[0], B[1] - A[1])
            dir2 = (D[0] - C[0], D[1] - C[1])
            # Векторное произведение
            cross_product = dir1[0] * dir2[1] - dir1[1] * dir2[0]
        # Если отрезки параллельны, пропускаем
            if abs(cross_product) < 1e-9:
                continue
            # Вектор от А до С
            vec = (C[0] - A[0], C[1] - A[1])
                # Параметры пересечения

            t = (vec[0] * (-dir2[1]) + dir2[0] * vec[1]) / cross_product 
            s = (dir1[0] * vec[1] - dir1[1] * vec[0]) / cross_product

            # Проверка пересечения 
            if 0 <= t <= 1 and 0<= s <= 1 :
                crossings += 1           

    return crossings


# In[12]:


G = load_graph_from_gml("simulated_annealing_layout.gml")
G = G.to_undirected()


# In[13]:


print(f"Число пересечений рёбер: {count_crossings(G)}")


# In[24]:


def parallel_directions_case(a,b,c, d):
    t = -1
    ab = (b[0] - a[0],b[1] - a[1])
    #stretch of vector formed by an edge to get the other edge
    stretch_c = 1.0* (c[0] - a[0]) / ab[0]
    stretch_d = 1.0* (d[0] - a[0]) / ab[0]
    print( "parallel a,b,c,d", a,b,c,d)
    print("stretch_c, stretch_d=", stretch_c, stretch_d)
    #Check if node c is on the line of ab AKA the edges are on the same line if abs(c[1] - a[1] - stretch_c * ab[1]) ‹ 1e-9:
    if 0 < stretch_c <= 1 or 0 < stretch_d <= 1 or stretch_c*stretch_d < 0:
        t = min(abs (stretch_c), abs(stretch_d))
        return t, t
    return -1, -1 
def intersect_param_cross_product(a,b,c,d) :
    ab = (b[0] - a[0],b[1] - a[1])
    cd = (d[0] - c[0], d[1] - c [1])
    cross_product = ab[0] * cd[1] - ab[1] * cd[0]
    # Пропуск параллельных рёбер
    #if torch. abs(cross_product) ‹ 1e-9: 
    if abs ( cross_product ) < 1e-9:
        print("cross_product is super small")
        return parallel_directions_case(a,b,c, d)
    # Вычисление параметров пересечения
    ac = (c[0] - a[0] , c[1] - a[1])
    t = (ac[0] * cd[1] - ac[1] * cd[0]) / cross_product
    s = (ac[0] * ab[1] - ac [1] * ab[0]) / cross_product
    return t,s
def count_crossings(G, pos=None, with_print_out = False):
    crossings = 0
    edges = list(G.edges())
    if pos is not None:
    # Преобразуем позиции в словарь
        pos_dict = {node: (pos [i][0]. item(), pos[i][1]. item()) for i, node in enumerate(G. nodes())}
    else:
        pos_dict = {node: (G.nodes [node] ['graphics' ]['x'], G.nodes [node][ 'graphics']['y']) for node in G.nodes()}
    # Проверяем каждую пару рёбер
    edge_pairs = list(combinations(edges, 2))
    for (u1, v1), (u2, v2) in edge_pairs:
        if u1 in {u2,v2} or v1 in {u2, v2}:
            continue
        # Координаты точек
        A = pos_dict[u1]
        B = pos_dict[v1]
        C = pos_dict[u2]
        D = pos_dict[v2]
        if with_print_out:
            print("crossing of of ",u1,v1," coord",A, B," with ", u2, v2, "coord ",C,D)
        #
        t,s = intersect_param_cross_product(A, B,C, D)
        
        # Проверка пересечения
        if 0 <= t <= 1 and 0 <= s <= 1:
            crossings += 1
            if with_print_out:
                print("crossing of of ",u1,v1," with ",u2,v2)
    return crossings


# In[ ]:


G = load_graph_from_gml("simulated_annealing_layout.gml")
G = G.to_undirected()



# In[25]:


print(f"Число пересечений рёбер: {count_crossings(G)}")

