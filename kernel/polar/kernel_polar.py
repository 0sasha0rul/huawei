#!/usr/bin/env python
# coding: utf-8

# In[3]:


import torch
import networkx as nx 
from itertools import combinations 
import matplotlib.pyplot as plt 
import math 
import numpy as np
import torch.optim as optim
import json 
import os 
import sys
import dash_cytoscape as cy
import random
torch.manual_seed(239) 


# In[4]:


def arrange_nodes_on_circle(G, radius):
    n = G.number_of_nodes()
    new_positions = {}
    for i, node in enumerate(G.nodes()):
        theta = (2 * math.pi * i) / n
        x = radius * math.cos(theta)
        y = radius * math.sin(theta)
        new_positions[node] = (x, y)
        G.nodes[node]['polar_coords'] = {'r': radius, 'theta': theta}
        G.nodes[node]['graphics'] = {'x': x, 'y': y}
    return new_positions


# In[5]:


def save_graph_to_svg(G, pos, filename):
    pos_dict = {node_list[i]: (pos[i][0].item(), pos[i][1].item()) 
                for i, node in enumerate(G.nodes())}
    plt.figure(figsize=(8, 8))
    nx.draw(G, pos=pos_dict, with_labels=True, node_color='lightblue', edge_color='gray')
    plt.savefig(filename, format='svg')
    plt.close()
    print(f"Граф сохранён в файл {filename}")


# In[6]:


def count_crossings(G, pos=None):
    crossings = 0
    edges = list(G.edges())
    
    pos_dict = {}
    if pos is not None:
        pos_dict = {node: (pos[i][0].item(), pos[i][1].item()) for i, node in enumerate(G.nodes())}
    else:
        pos_dict = {node: (G.nodes[node]['graphics']['x'], G.nodes[node]['graphics']['y']) for node in G.nodes()}
    
    for (u1, v1), (u2, v2) in combinations(edges, 2):
        A = pos_dict[u1]
        B = pos_dict[v1]
        C = pos_dict[u2]
        D = pos_dict[v2]
        
        dir1 = (B[0]-A[0], B[1]-A[1])
        dir2 = (D[0]-C[0], D[1]-C[1])
        cross_product = dir1[0] * dir2[1] - dir1[1] * dir2[0]
        
        if abs(cross_product) < 1e-9:
            continue
            
        t = ((C[0]-A[0])*(-dir2[1]) + dir2[0]*(C[1]-A[1])) / cross_product
        s = (dir1[0]*(C[1]-A[1]) - dir1[1]*(C[0]-A[0])) / cross_product

        if 0 <= t <= 1 and 0 <= s <= 1:
            crossings += 1
            
    return crossings


# In[7]:


def cartesian_to_polar(pos):
    x = pos[:, 0]
    y = pos[:, 1]
    r = torch.sqrt(x**2 + y**2)
    theta = torch.atan2(y, x)
    return torch.stack([x, y, r, theta], dim=1)


# In[8]:


def compute_crossing_loss(pos, edges, k=10.0, margin=0.05):
    crossing_loss = torch.tensor(0.0, dtype=torch.float32)
    edge_pairs = list(combinations(edges, 2))
    
    for (u1, v1), (u2, v2) in edge_pairs:
        a = pos[u1, :2]
        b = pos[v1, :2]
        c = pos[u2, :2]
        d = pos[v2, :2]
        
        ab = b - a
        cd = d - c
        cross_product = ab[0]*cd[1] - ab[1]*cd[0] + 1e-8
        
        ac = c - a
        t = (ac[0]*(-cd[1]) + cd[0]*ac[1]) / cross_product
        s = (ab[0]*ac[1] - ab[1]*ac[0]) / cross_product
        
        t_penalty = torch.sigmoid(k*(t + margin)) * torch.sigmoid(k*(1 - t + margin))
        s_penalty = torch.sigmoid(k*(s + margin)) * torch.sigmoid(k*(1 - s + margin))
        
        crossing_loss += torch.log(1 + t_penalty * s_penalty)

    return crossing_loss / max(1, len(edge_pairs))


# In[9]:


def compute_node_distance_loss(pos, min_distance=50.0):
    loss = torch.tensor(0.0, dtype=torch.float32)
    N = pos.shape[0]
    
    for i in range(N):
        for j in range(i + 1, N):
            delta = pos[i, :2] - pos[j, :2]
            distance = torch.sqrt((delta**2).sum())
            loss += torch.relu(min_distance - distance)**2
            
    return loss / (N*(N-1)/2)


# In[10]:


def compute_radius_regularization(pos_r, base_radius=300.0):
    return torch.mean((pos_r - base_radius)**2)


# In[21]:


G = nx.read_gml('output_1_spqr_369.gml', label='id')
G = G.to_undirected()
node_list = list(G.nodes())
node_to_idx = {node: i for i, node in enumerate(node_list)}
edges = [(node_to_idx[u], node_to_idx[v]) for u, v in G.edges()]


# In[22]:


circle_pos = arrange_nodes_on_circle(G, radius=300)


# In[23]:


best_crossings = float('inf')
best_pos_theta = None
best_G = None

initial_thetas = [G.nodes[node]['polar_coords']['theta'] for node in node_list]
pos_theta = torch.nn.Parameter(torch.tensor(initial_thetas, dtype=torch.float32), requires_grad=True)


# In[14]:


def get_pos():
    r = torch.tensor([G.nodes[node]['polar_coords']['r'] for node in node_list], dtype=torch.float32)
    theta = pos_theta % (2 * math.pi)  # Ограничение углов
    x = r * torch.cos(theta + 1e-8)
    y = r * torch.sin(theta + 1e-8)
    return torch.stack([x, y, r, theta], dim=1)


# In[29]:


lr = 0.05
k_param = 15
num_epochs = 100
mutation_probability = 0.1

optimizer = optim.Adam([pos_theta], lr=lr)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)


# In[30]:


for epoch in range(num_epochs):
    optimizer.zero_grad()
    current_pos = get_pos()
    
    
    if not torch.isfinite(current_pos).all():
        print("Обнаружены нечисловые значения! Сброс параметров.")
        pos_theta.data = torch.fmod(pos_theta.data, 2*math.pi)
        continue
    
    crossing_loss = compute_crossing_loss(current_pos, edges, k=k_param)
    distance_loss = compute_node_distance_loss(current_pos)
    total_loss = 0.6*crossing_loss + 0.3*distance_loss + 0.1*torch.mean(pos_theta**2)
    
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_([pos_theta], max_norm=1.0)
    optimizer.step()
    scheduler.step(total_loss)
    
    with torch.no_grad():
        grad_norms = torch.abs(pos_theta.grad)
        for i in range(len(pos_theta)):
            if random.random() < mutation_probability and grad_norms[i] > 0.1:
                pos_theta[i] += 0.1 * torch.sign(pos_theta.grad[i])
    
    updated_pos = get_pos().detach().numpy()
    for i, node in enumerate(node_list):
        G.nodes[node]['graphics'].update(x=updated_pos[i,0], y=updated_pos[i,1])
        G.nodes[node]['polar_coords']['theta'] = updated_pos[i,3]
    
    curr_crossings = count_crossings(G, updated_pos)
    if curr_crossings < best_crossings:
        best_crossings = curr_crossings
        best_pos_theta = pos_theta.clone().detach()
        best_G = G.copy()
        print(f"New best crossings: {best_crossings} at epoch {epoch}")
    
    if epoch % 10 == 0:
        print(f'Epoch {epoch:3d} | Loss: {total_loss.item():.2f} | Crossings: {curr_crossings} | LR: {optimizer.param_groups[0]["lr"]:.5f}')
        save_graph_to_svg(G, updated_pos, f'graph_epoch_{epoch}.svg')

# Восстановление лучшей конфигурации
if best_G is not None:
    G = best_G
    pos_theta.data = best_pos_theta.data
    print(f"Restored best configuration with {best_crossings} crossings")


# In[23]:


def compute_radius_loss(pos, edges, k=30.0, margin=0.1, base_radius=300.0):
    """Комбинированная функция потерь для оптимизации радиусов"""
    # Основная потеря на пересечения
    crossing_loss = compute_crossing_loss(pos, edges, k=k, margin=margin)
    
    # Регуляризация к базовому радиусу (мягкое притяжение)
    radius_diff = pos[:, 2] - base_radius
    radius_reg = torch.mean(torch.log(1 + radius_diff**2))
    
    # Потеря на равномерное распределение радиусов
    sorted_r = torch.sort(pos[:, 2])[0]
    spacing_loss = torch.mean((sorted_r[1:] - sorted_r[:-1] - 10.0)**2)
    
    # Комбинирование компонент
    return 0.5 * crossing_loss + 0.3 * radius_reg + 0.2 * spacing_loss


# In[24]:


def get_pos_radius(theta_values, radius_values):
    """Генерация позиций с проверкой стабильности"""
    theta_tensor = torch.tensor(theta_values, dtype=torch.float32)
    
    # Ограничение и стабилизация радиусов
    r = torch.clamp(radius_values, min=50.0, max=600.0) + 1e-8
    
    # Стабилизация тригонометрических вычислений
    cos_theta = torch.cos(theta_tensor + 1e-8)
    sin_theta = torch.sin(theta_tensor + 1e-8)
    
    x = r * cos_theta
    y = r * sin_theta
    
    # Проверка числовой стабильности
    assert torch.isfinite(x).all(), "Ошибка: X содержит нечисловые значения!"
    assert torch.isfinite(y).all(), "Ошибка: Y содержит нечисловые значения!"
    
    return torch.stack([x, y, r, theta_tensor], dim=1)


# In[25]:


def optimize_radii(G, theta_values, initial_radii, edges, num_epochs=200):
    """Основная функция оптимизации радиусов"""
    # Инициализация параметров
    pos_r = torch.nn.Parameter(torch.tensor(initial_radii, dtype=torch.float32), requires_grad=True)
    
    # Настройка оптимизатора
    optimizer = optim.Adam([pos_r], lr=0.01, betas=(0.8, 0.9))
    scheduler = optim.lr_scheduler.CyclicLR(
        optimizer,
        base_lr=0.001,
        max_lr=0.1,
        step_size_up=20,
        cycle_momentum=False
    )
    
    best_crossings = float('inf')
    best_radii = None
    
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        
        # Генерация текущих позиций
        current_pos = get_pos_radius(theta_values, pos_r)
        
        # Пропуск невалидных итераций
        if not torch.isfinite(current_pos).all():
            print("Обнаружены нечисловые значения! Сброс параметров.")
            pos_r.data = torch.clamp(pos_r.data, 100.0, 500.0)
            continue
        
        # Нормализация радиусов
        with torch.no_grad():
            pos_r.data = (pos_r.data - pos_r.data.mean()) / (pos_r.data.std() + 1e-8) * 100 + 300
        
        # Вычисление потерь
        total_loss = compute_radius_loss(current_pos, edges)
        
        # Обратное распространение
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_([pos_r], max_norm=2.0)
        optimizer.step()
        scheduler.step()
        
        # Обновление графа
        updated_pos = current_pos.detach().numpy()
        curr_crossings = count_crossings(G, updated_pos)
        
        # Сохранение лучшей конфигурации
        if curr_crossings < best_crossings:
            best_crossings = curr_crossings
            best_radii = pos_r.clone().detach()
            print(f"New best crossings: {best_crossings} at epoch {epoch}")
        
        # Логирование
        if epoch % 10 == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f'Epoch {epoch:3d} | Loss: {total_loss.item():.2f} | Crossings: {curr_crossings} | LR: {lr:.5f}')
            save_graph_to_svg(G, updated_pos, f'graph_radius_epoch_{epoch}.svg')
    
    # Восстановление лучших параметров
    if best_radii is not None:
        pos_r.data = best_radii.data
        final_pos = get_pos_radius(theta_values, pos_r).detach().numpy()
        final_crossings = count_crossings(G, final_pos)
        print(f'Final crossings after radius optimization: {final_crossings}')
    
    return pos_r.detach().numpy()


# In[ ]:


def save_graph_to_gml(G, pos, filename):
    """
    Сохраняет граф G в GML файл, обновляя для каждого узла верхнеуровневые атрибуты x и y
    на основе pos, где:
      - pos[i][0] -> x,
      - pos[i][1] -> y.
    Остальные атрибуты (например, внутри блока 'graphics') остаются без изменений.
    """
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("graph\n[\n")
        # Сохраняем узлы
        for i, (node, data) in enumerate(G.nodes(data=True)):
            # Если pos[i][0] является тензором, извлекаем значение через .item()
            if hasattr(pos[i][0], "item"):
                x_val = pos[i][0].item()
                y_val = pos[i][1].item()
            else:
                x_val = pos[i][0]
                y_val = pos[i][1]
            f.write("  node\n  [\n")
            f.write(f"    id {node}\n")
            f.write(f"    label \"{data.get('label', str(node))}\"\n")
            f.write(f"    template \"{data.get('template', '')}\"\n")
            # Блок graphics – обновляем x и y по pos
            graphics = data.get('graphics', {})
            f.write("    graphics\n    [\n")
            f.write(f"      x {x_val:.10f}\n")
            f.write(f"      y {y_val:.10f}\n")
            f.write(f"      w {graphics.get('w', 20.0)}\n")
            f.write(f"      h {graphics.get('h', 20.0)}\n")
            f.write(f"      fill \"{graphics.get('fill', '#FFFFFF')}\"\n")
            f.write(f"      fillbg \"{graphics.get('fillbg', '#000000')}\"\n")
            f.write(f"      outline \"{graphics.get('outline', '#000000')}\"\n")
            f.write(f"      pattern \"{graphics.get('pattern', 'Solid')}\"\n")
            f.write(f"      stipple \"{graphics.get('stipple', 'Solid')}\"\n")
            f.write(f"      lineWidth {graphics.get('lineWidth', 1.0)}\n")
            f.write(f"      type \"{graphics.get('type', 'Rect')}\"\n")
            f.write("    ]\n")
            # Верхнеуровневые поля x и y
            f.write(f"    x {x_val:.10f}\n")
            f.write(f"    y {y_val:.10f}\n")
            f.write("  ]\n")
        
        # Сохраняем рёбра
        for u, v, data in G.edges(data=True):
            f.write("  edge\n  [\n")
            f.write(f"    source {u}\n")
            f.write(f"    target {v}\n")
            graphics = data.get('graphics', {})
            f.write("    graphics\n    [\n")
            f.write(f"      type \"{graphics.get('type', 'line')}\"\n")
            f.write(f"      arrow \"{graphics.get('arrow', 'last')}\"\n")
            f.write(f"      stipple \"{graphics.get('stipple', 'Solid')}\"\n")
            f.write(f"      lineWidth {graphics.get('lineWidth', 1.0)}\n")
            f.write(f"      fill \"{graphics.get('fill', '#000000')}\"\n")
            f.write("    ]\n")
            f.write("  ]\n")
        f.write("]\n")
    print(f"Граф сохранён в файл {filename}")



# In[126]:


if best_G is not None:
    theta_fixed = [best_G.nodes[node]['polar_coords']['theta'] for node in node_list]
    initial_radii = [best_G.nodes[node]['polar_coords']['r'] for node in node_list]
    
    final_radii = optimize_radii(
        G=best_G,
        theta_values=theta_fixed,
        initial_radii=initial_radii,
        edges=edges,
        num_epochs=50
    )
    # Сохранение финального результата
    final_pos = get_pos_radius(theta_fixed, torch.tensor(final_radii)).numpy()
    save_graph_to_svg(best_G, final_pos, 'final_optimized_graph.svg')
    save_graph_to_gml(best_G, final_pos, 'final_optimized_graph.gml')
else:
    print("Ошибка: Лучшая конфигурация углов не найдена!")


# In[ ]:


pos = []
for i in range(len(final_pos)):
    pos.append([final_pos[i][0], final_pos[i][0]])
pos


# In[25]:


def distance_point_to_edge(P, A, B):

    """ Compute the distance between a point P and an edge defined by endpoints A and B.'
    Parameters:
    P (tuple): Coordinates of the point (x_p, y_p).
    A (tuple): Coordinates of the first endpoint of the edge (x1, y1).
    B (tuple): Coordinates of the second endpoint of the edge (x2, y2).
    Returns:
    float: The shortest distance between the point and the edge. """ 

    x_p, y_p = P

    x1, y1 = A 
    x2, y2 = B

    # Step 1: Compute the distance to the infinite line through A and B 
    numerator = abs((x2-x1) * (y1-y_p) - (x1-x_p) * (y2-y1)) 
    denominator = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    d = numerator / denominator

    # Step 2: Check if the projection of P lies on the edge 
    t=((x_p - x1)*(x2 - x1)+(y_p - y1) * (y2 - y1)) / ((x2-x1)** 2+(y2 - y1)**2)

    if 0 <= t <= 1:
        # Projection lies on the edge, so the distance is d 
        return d

    else:
        # Projection does not lie on the edge, compute distance to the closest endpoint
        d_A=math.sqrt((x_p - x1)**2 + (y_p - y1)**2) 
        d_B=math.sqrt((x_p - x2)**2 + (y_p - y2)**2) 
        return min(d_A, d_B)


# In[26]:


def compute_nodes_edges_dist_loss (pos, edges, sensitivityRadius=0.7): 
    D = torch.tensor(0.0)
    for v in pos:
        for e in edges:
            a, b = pos[e[0]], pos[e[1]] 
            if not (torch.equal (v,a) or torch.equal (v,b)): 
                d = distance_point_to_edge(v,a,b) 
                if d < sensitivityRadius: 
                    D -= math.sqrt(d)

    return D


# In[27]:


def compute_length_loss (pos, edges):
    length_loss = torch.tensor(0.0)

    for u, v in edges:
        length_loss += torch.sum((pos[u] - pos[v])**2)

    return length_loss


# In[28]:


def compute_node_distance_loss(pos, min_distance=0.5):

    n_nodes = pos.shape[0]
    distance_loss = torch.tensor(0.0)

    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            dist = torch.sum((pos[i] - pos[j])**2)
            if dist < min_distance**2:
                distance_loss -= dist #+= (min_distance**2 -  dist)**2
    return distance_loss


# In[29]:


def compute_angle_loss(pos, edges, min_angle=0.2):

    angle_loss = torch.tensor(0.0)
    for u, v in edges:
        for w in G.neighbors(u):
            if w == v:
                continue
            dir1 = pos[v] - pos[u] 
            dir2 = pos[w] - pos[u] 
            cos_angle = torch.dot(dir1, dir2) / (torch.norm(dir1) * torch.norm(dir2))
            angle = torch.acos(torch.clamp(cos_angle, -1.0, 1.0))

            if angle < min_angle:
                angle_loss += (min_angle - angle)**2

    return angle_loss


# In[30]:


def compute_symmetry_loss(pos, radius=1.0):

    center = torch.mean(pos, dim=0)
    distances = torch.norm(pos- center, dim=1)
    symmetry_loss = torch.sum((distances - radius)**2)
    
    return symmetry_loss


# In[31]:


def verticalLinesPreference_lost(pos, M=0.1):

    vert_lines_loss = torch.tensor(0.0)
    nodes_pairs = list(combinations (pos, 2))
    for u, v in nodes_pairs:
        u_x, v_x = u[0], v[0]
        line_error=abs(u_x-v_x)
        if line_error < M:
            vert_lines_loss += line_error

    return vert_lines_loss


# In[36]:


for epoch in range(50):
    optimizer.zero_grad()
    current_pos = get_pos()[:, :2]  # Получаем обновленные позиции (тензор [N, 4])
    print(current_pos)
    # Вычисляем компоненты потерь.
    # Важно: создаем начальные значения с помощью torch.zeros(), чтобы они были корректными leaf-тензорами.
    #crossing_loss_val = compute_crossing_loss(current_pos, edges, k=1)
    length_loss_val = compute_length_loss(current_pos, edges)         # Если реализована
    vertex_loss_val = compute_node_distance_loss(current_pos, min_distance=1)
    angle_loss_val = compute_angle_loss(current_pos, edges)            # Если реализована
    symmetry_loss_val = compute_symmetry_loss(current_pos)             # Если реализована
    distNodesToEdges_loss_val = compute_nodes_edges_dist_loss(current_pos, edges, 0.1)
    vertLine_loss_val = verticalLinesPreference_lost(current_pos, 0.01)

    invV = 1.0 / len(current_pos)
    # Пример объединения потерь (подберите веса согласно вашим требованиям)
    total_loss = invV * symmetry_loss_val + vertex_loss_val + angle_loss_val + \
                 len(current_pos) * distNodesToEdges_loss_val + vertLine_loss_val

    total_loss.backward()  # Здесь не используем retain_graph=True, т.к. новый граф строится на каждой итерации
    optimizer.step()

    if epoch == 1 or epoch == 49:
        print("invV*symmetry_loss, vertex_loss, angle_loss, V*distNodesToEdges_loss, invV*crossing_loss, invV*vertLine_loss")
        # Обратите внимание: current_pos.grad может быть None, если current_pos не является leaf-тензором.
        # Обычно отслеживают градиенты оптимизируемых параметров, например, pos_theta.
        print(f"Gradient for vertex 4: {pos_theta.grad[4]}")
        print(f'Epoch {epoch}, Loss: {total_loss.item()}')

    save_graph_to_svg(G, current_pos, 'graph_final.svg')


# In[ ]:





# In[ ]:




