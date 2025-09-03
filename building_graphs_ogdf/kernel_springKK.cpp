#include <ogdf/basic/Graph.h>
#include <ogdf/basic/GraphAttributes.h>
#include <ogdf/fileformats/GraphIO.h>
#include <ogdf/energybased/StressMinimization.h>
#include <ogdf/energybased/SpringEmbedderKK.h>
#include <iostream>
#include <fstream>
#include <ogdf/basic/Graph.h>
#include <ogdf/basic/GraphAttributes.h>
#include <ogdf/fileformats/GraphIO.h>
#include <ogdf/energybased/SpringEmbedderKK.h>

using namespace ogdf;

int main() {
    // Загрузка графа из GML
    Graph G;
    GraphAttributes GA(G, GraphAttributes::nodeGraphics | GraphAttributes::edgeGraphics);
    
    if (!GraphIO::read(GA, G, "simulated_annealing_layout_39.gml", GraphIO::readGML)) {
        std::cerr << "Ошибка загрузки файла!" << std::endl;
        return 1;
    }

    // Инициализация SpringEmbedderKK
    SpringEmbedderKK layout;

    // Настройки:
    layout.setUseLayout(true);  // Учитывать текущие координаты вершин
    //layout.setIterations(100);  // Число итераций
    layout.setStopTolerance(0.01);  // Критерий остановки

    // Применение алгоритма
    layout.call(GA);

    // Сохранение результата
    GraphIO::write(GA, "SpringEmbedderKK_39.gml", GraphIO::writeGML);
    GraphIO::write(GA, "SpringEmbedderKK_39.svg", GraphIO::drawSVG);

    return 0;
}