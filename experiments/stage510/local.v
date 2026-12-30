// Two equal word rings. Only the front group of each can start.
module windowed #(parameter D=16, POLICY=0, W=$clog2(D), S=D/2)(
    input clk,input reset,input [1:0] req,input [9:0] id0,id1,output [1:0] grant,
    output request,input accept,output [11:0] address,output [W-1:0] ticket,
    input response,input [W-1:0] returned,input [31:0] din,
    output result,output reg [9:0] tag,output [59:0] sums);
reg writing,turn,active;
reg [9:0] current;
reg [1:0] send_term,term;
reg [W-2:0] wr[0:1],rd[0:1];
reg [W-1:0] used[0:1];
reg [31:0] data[0:D-1];
reg [8:0] ids[0:D/4-1];
reg [D-1:0] filled;
wire issue;
wire [9:0] job;
dispatch queue(clk,reset,req,id0,id1,!writing,grant,issue,job);
wire [1:0] first,complete;
genvar g;
generate for(g=0;g<2;g=g+1) begin: front
    assign first[g]=filled[g*S+rd[g]];
    assign complete[g]=&filled[g*S+((rd[g]>>2)*4) +: 4];
end endgenerate
wire [1:0] eligible=(POLICY==0 || (POLICY==2 && !complete)) ? first : complete;
wire selected=(term!=0) ? active : (eligible[turn] ? turn : !turn);
wire [W-1:0] index={selected,rd[selected]};
wire valid=(term!=0) ? filled[index] : |eligible;
wire ready;
wire pop=valid && ready;
wire flow=current[9];
assign address={current,send_term};
assign ticket={flow,wr[flow]};
assign request=writing && !reset && (used[flow]<S || (pop && flow==selected));
wire push=request && accept;
wire [31:0] unused;
head engine(clk,reset,valid,term==0,term==3,data[index],ready,unused,result,sums);
integer i;
always @(posedge clk) begin
    if(reset) begin
        writing<=0; current<=0; turn<=0; active<=0; send_term<=0; term<=0;
        filled<=0; tag<=0;
        for(i=0;i<2;i=i+1) begin wr[i]<=0; rd[i]<=0; used[i]<=0; end
    end else begin
        if(issue) begin writing<=1; current<=job; end
        if(push) begin
            wr[flow]<=wr[flow]+1'b1;
            send_term<=send_term+1'b1;
            if(send_term==3) begin
                ids[ticket>>2]<=current[8:0];
                writing<=0;
            end
        end
        if(response) begin data[returned]<=din; filled[returned]<=1; end
        if(pop) begin
            filled[index]<=0;
            rd[selected]<=rd[selected]+1'b1;
            active<=selected;
            term<=term+1'b1;
            if(term==3) begin
                tag<={selected,ids[index>>2]};
                turn<=!selected;
            end
        end
        for(i=0;i<2;i=i+1)
            used[i]<=used[i]+(push && flow==i)-(pop && selected==i);
    end
end
endmodule
