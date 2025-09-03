#include <ogdf/basic/Graph.h>
#include <ogdf/basic/GraphAttributes.h>
#include <ogdf/fileformats/GraphIO.h>
#include <ogdf/energybased/StressMinimization.h>

using namespace ogdf;

int main() {
    // Загрузка графа
    Graph G;
    GraphAttributes GA(G, 
        GraphAttributes::nodeGraphics | 
        GraphAttributes::edgeGraphics |
        GraphAttributes::nodeStyle |
        GraphAttributes::edgeStyle
    );
    
    if (!GraphIO::read(GA, G, "simulated_annealing_layout_39.gml", GraphIO::readGML)) {
        std::cerr << "Ошибка загрузки файла!" << std::endl;
        return 1;
    }

    // Инициализация StressMinimization
    StressMinimization stressLayout;

    // Настройки для мягкой корректировки:
    stressLayout.setIterations(50);       // Уменьшенное число итераций
    
    // Для старых версий OGDF:
    //stressLayout.setConvergenceThreshold(0.001); // Альтернативное название
    stressLayout.setEdgeCosts(1.0);       // Фиксированные веса рёбер
    
    // Сохранение текущих позиций
    stressLayout.fixXCoordinates(false);  // Разрешаем изменение X
    stressLayout.fixYCoordinates(false);  // Разрешаем изменение Y

    // Применение алгоритма
    stressLayout.call(GA);

    // Сохранение результата
    GraphIO::write(GA, "stress_correction_39.gml", GraphIO::writeGML);
    GraphIO::write(GA, "stress_correction_39.svg", GraphIO::drawSVG);

    std::cout << "Корректировка завершена. Результат сохранен." << std::endl;
    return 0;
}