#include <ogdf/basic/Graph.h>
#include <ogdf/basic/GraphAttributes.h>
#include <ogdf/layered/HierarchyLevels.h>
#include <ogdf/layered/Hierarchy.h>
#include <ogdf/layered/LayeredCrossMinModule.h>
#include <ogdf/fileformats/GraphIO.h>

using namespace ogdf;

class GroupAwareLayout : public FastHierarchyLayout {
public:
    GroupAwareLayout(double groupSpacing = 20.0) 
        : m_groupSpacing(groupSpacing) {}

    void call(HierarchyLevels& levels, GraphAttributes& GA) override {
        FastHierarchyLayout::call(levels, GA);

        NodeArray<int> groups(GA.constGraph(), -1);

        for (int i = 0; i < levels.size(); i++) {
            double x = 0.0;
            int prevGroup = -1;

            for (node v : levels[i]) {  
                if (prevGroup != -1 && groups[v] != prevGroup) {
                    x += m_groupSpacing;
                }
                GA.x(v) = x;
                x += GA.width(v) + m_baseSeparation;
                prevGroup = groups[v];
            }
        }
    }

protected:
    double m_baseSeparation = 10.0;
    double m_groupSpacing;
};

int main() {
    Graph G;
    GraphAttributes GA(G, GraphAttributes::nodeGraphics | GraphAttributes::edgeGraphics);

    node a = G.newNode();
    node b = G.newNode();
    node c = G.newNode();
    node d = G.newNode();
    
    G.newEdge(a, b);
    G.newEdge(b, c);
    G.newEdge(c, d);

    HierarchicalLayout hl;
    hl.setLayout(new GroupAwareLayout(30.0));

    hl.call(GA);

    GraphIO::write(GA, "output.svg", GraphIO::drawSVG);

    return 0;
}
